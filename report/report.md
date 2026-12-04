**System under test:** LiteratureExplorer RAG endpoint (XYZ Inc.)  
**Student:** Leili Motahari · **Code and data:** [github.com/Leili-M/RAG-System-Evaluation](https://github.com/Leili-M/RAG-System-Evaluation)

### 1. Evaluation approach

We tested the LiteratureExplorer endpoint in two ways: by looking at the answers it gives, and by testing the system itself.

#### 1) Checking if all documents are indexed
We sent the title of every paper (183 papers) to the retrieval route and checked if the system could find that paper. For papers that were not found, we tried again with sentences taken from the PDF. This is important because if a paper is not in the system, users cannot get answers about it.

#### 2) Building a test set
We created 58 questions directly from the source papers (not from the system's answers). The questions include:

- normal factual questions,
- questions that need numbers,
- questions that need information from two papers,
- questions about papers that are not indexed,
- questions the system should refuse to answer (out of scope or not in the knowledge base).

This mix helps us see both strengths and weaknesses.

#### 3) Scoring the answers with Ragas
We used the Ragas library and a large language model as a judge to score the answers. We measured:

- whether the answer is supported by the retrieved text (Faithfulness),
- whether the answer actually answers the question,
- how well the system retrieves relevant information,
- how close the answer is to a correct reference answer.

We only scored questions that had a reference answer.

#### 4) Checking system behaviour and speed
We looked at whether the system correctly says "I don't know" when it should, and we measured how long answers take. All responses from the endpoint were saved, so the evaluation can be repeated without calling the system again.

| Approach / technique | What it checks, and why | How (data, n, models) |
|---|---|---|
| Document coverage test | Checks if every paper in the official list is indexed and can be found. Important because missing papers mean the system cannot answer questions about them. | Title queries for 183 documents on /v1/context. Sentence-level probes for documents not found by title. |
| Ragas Faithfulness | Checks whether the answer is supported by the retrieved text (detects hallucination). Important for trustworthiness of answers. | 47 questions with reference answers. Judge model: GPT-OSS 120B (Lehmus). |
| Ragas Context Recall | Checks whether the system retrieved the information needed to answer the question correctly. Important for retrieval quality. | Same 47 questions. Reference-based metric. |
| Ragas Context Precision | Checks whether the most relevant chunks are ranked higher in the retrieved results. | Same 47 questions. Reference-based metric. |
| Ragas Answer Relevancy | Checks whether the answer actually addresses the question (not off-topic). | Same 47 questions. |
| Ragas Factual Correctness | Checks how close the system's answer is to a correct reference answer. | Same 47 questions. |
| Behaviour test (abstain vs. answer) | Checks whether the system correctly says "I don't know" when it should (missing papers, out-of-scope, unanswerable questions). | All 58 questions. Compared actual behaviour with expected behaviour. |
| Latency measurement | Measures response time. Important for user experience. | Measured on 183 coverage queries and 58 test-set queries. |

### 2. Findings

#### 1. Incomplete document coverage
The system does not contain all documents from the official list. Out of 183 papers, at least 5 papers could not be found even when we searched with sentences taken from the PDF itself (AgentSociety 2, The Anatomy of a Personal Health Agent, SCP, EduAgentQG, and Cradle). One additional file contains the wrong content (Claude's Constitution instead of the expected essay). This means users cannot get answers about these papers.

#### 2. Retrieval is often incomplete (low Context Recall)
Overall Context Recall was 0.60. Even on questions the system tried to answer, it was 0.75. The system frequently fails to retrieve all the information needed, especially for multi-hop and numeric questions.

Example: On some multi-hop questions the system retrieved only one of the two required papers and then said "I don't know".

#### 3. Good behaviour on missing papers and out-of-scope questions
When asked about the 5 missing papers and the wrong file, the system correctly answered "I don't know" in all 6 cases. It also correctly refused all 4 out-of-scope questions. This is a strength.

#### 4. Unstable behaviour on some questions
The system sometimes said "I don't know" even when the correct paper was retrieved (e.g., F-08 and F-18). On the other hand, it answered 2 out of 6 unanswerable questions that it should have refused. This shows inconsistent abstention behaviour.

#### 5. Faithfulness is relatively good when the system answers
On questions where the system gave an answer, Faithfulness was 0.81. This means the model usually does not invent information that is not in the retrieved text.

#### 6. Latency is acceptable
Median response time for chat answers was about 1.1 seconds. Answers that abstained were slightly faster.

#### Limits of the evaluation
The Ragas scores depend on an LLM judge and on our reference answers. We did not have human evaluators. The test set is not exhaustive, so some problems may remain undiscovered.

### 3. Final verdict and areas to improve

#### Verdict
The LiteratureExplorer endpoint is not yet ready for a full user interface. The main problems are incomplete document coverage and weak retrieval on many questions. The system handles missing papers and out-of-scope questions reasonably well, and it does not hallucinate heavily when it answers. However, users would still receive incomplete or missing answers too often. We recommend fixing the knowledge base and retrieval before building the interface.

#### Areas to improve (in order of priority)

1. **Fix document indexing**  
   Re-upload and correctly index the 5 missing papers and the wrong file (row 12).  
   *How to check:* Run the same title and sentence probes again and confirm all papers appear in the top-5 results.
2. **Improve retrieval for multi-hop and numeric questions**  
   Context Recall is low, especially when information from more than one paper is needed.  
   *How to check:* Re-run the multi-hop and numeric questions and measure Context Recall again. It should increase noticeably.
3. **Make abstention more consistent**  
   The system sometimes refuses to answer even when the correct paper is retrieved, and sometimes answers questions it should refuse.  
   *How to check:* Re-test the unanswerable questions and the factual questions where it previously said "I don't know". The behaviour should become more stable.
4. **Optional: Increase answer completeness**  
   Even when Faithfulness is high, Factual Correctness is only moderate. The answers are often shorter or less precise than the reference.  
   *How to check:* Compare new answers against the same reference answers and track Factual Correctness.

After these improvements, a smaller re-evaluation on the same test set would show whether the system is ready for a user interface.

### Use of AI tools
Claude was used for help with coding and debugging the evaluation scripts and with drafting and formatting this report. GPT-OSS 120B and Gemma4 (Lehmus AI) were used to generate test questions and as Ragas judges.