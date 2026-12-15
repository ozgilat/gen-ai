# Prompt: final analysis of the RAG improvements (Rafael and Oz)

Use this prompt to rebuild, re-run, or extend the analysis. It is self-contained. Paste it into a new session with the repo `gen-ai` open.

---

## Role and goal

You are analysing a two-person course project (GenAI, Assignment 05). The assignment is a retrieval-augmented generation (RAG) system over IPCC climate reports. Rafael improved retrieval. Oz improved answer generation. The goal is to **measure what each change added compared with the original pipeline**, and to write the findings so they can be turned into a presentation.

Report only numbers that come from a real run. Never invent, round up, or "fill in" a result. If a number was not measured, say so.

## Project facts

- Corpus: 127 IPCC PDFs (AR5, AR6, SR1.5) in `data/ipcc_reports` (git-ignored).
- Chunking: `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` on PyMuPDF page text. Drop chunks of 50 characters or fewer. Result: 12,036 pages, 84,481 chunks.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, L2-normalised, FAISS index at `data/faiss_index` (Colab: `/content/drive/MyDrive/genai/faiss_index`). Build it once; reload it afterwards.
- Questions: `questions.csv`, 20 rows (`question`, `ground_truth`). Each `ground_truth` is a short phrase copied word for word from the reports. Do not edit it unless asked.
- LLM: `ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=5)`. Key from `.env` (`OPENAI_API_KEY`) locally, or the Colab Secrets sidebar. Never print, log, or commit the key. `.env` and `data/` are git-ignored.
- Existing notebooks: `Assignment_05_RAG_Rafael_Oz.ipynb` (the combined pipeline, sections 0 to 9) and `Analysis_Ablation.ipynb` (the ablation described here). Notes from Rafael are in `rafael.txt` (the saved file may be empty; ask before relying on it).

## Experimental design

### Retrievers (all return 4 chunks)

| Id | Definition |
|---|---|
| R0 | Dense search, FAISS similarity, top 4. **This is the original baseline.** |
| R1 | BM25 only. `BM25Retriever` with `k=20`, tokeniser `re.findall(r"\w+", text.lower())`, keep the first 4. |
| R2 | `EnsembleRetriever([BM25 k=20, dense k=20], weights=[0.5, 0.5])` (reciprocal rank fusion), keep the first 4. |
| R3 | R2 candidates, then `CrossEncoderReranker` with `cross-encoder/ms-marco-MiniLM-L-6-v2`, `top_n=4`, in a `ContextualCompressionRetriever`. **This is Rafael's final retriever.** |
| R4 | Dense k=20, then the same cross-encoder, top 4. Isolates the re-ranker from BM25. |

Warm each retriever up with one query before timing. Time each query with `time.perf_counter()`. Record the device (CPU or GPU).

### Generation (all use the same context format)

Context is `"\n---\n".join(f"[{i}] ({file}, p.{page})\n{chunk[:1000]}")` over the 4 chunks.

- **G0, free text.** `PROMPT_TEMPLATE | llm | StrOutputParser()`.
- **G1, structured, short prompt.** `PROMPT_TEMPLATE | llm.with_structured_output(CitedAnswer)`.
- **G2, structured, `PROMPT_V2`.** `PROMPT_V2 | llm.with_structured_output(CitedAnswer)`.

`PROMPT_TEMPLATE`:

- system: "You are a climate-science assistant answering strictly from the provided IPCC excerpts. Cite the excerpts you use as [1], [2], ... If the excerpts do not contain the answer, say so."
- human: "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

`PROMPT_V2`:

- system: "You answer climate-science questions using only the numbered IPCC excerpts provided.\n1) In `reasoning`, go through each excerpt and note any that state the quantity asked about, with its exact value, range, period and report.\n2) If excerpts disagree, prefer the one whose period and report match the question.\n3) Write `answer` copying numbers, units and bracketed ranges exactly. Do not round or paraphrase them.\n4) List the excerpt numbers you used in `citations`.\nIf no excerpt states the answer, set found=false and leave answer empty. Never use outside knowledge."
- human: "Excerpts:\n{context}\n\nQuestion: {question}"

`CitedAnswer` (Pydantic; the field descriptions are sent to the model as the schema, so keep them exactly):

- `reasoning: str` = "Private notes: for each excerpt, does it state the quantity asked about? Give its exact value, range, period and report. Not shown to the user."
- `found: bool` = "True only if an excerpt states the answer."
- `answer: str` = "One or two sentences. Copy numbers, units and bracketed ranges exactly as written, e.g. '0.20 [0.15 to 0.25] m'. Empty if found is false."
- `citations: List[int]` = "Numbers of the excerpts the answer relies on, e.g. [1, 3]."

Rendering for structured output: if `found` is false return "The provided excerpts do not contain the answer."; otherwise `answer` plus `Sources:` with file and page for each cited excerpt. The reasoning is never shown or scored.

### Grid

Run all 5 retrievers × 3 prompts = 15 combinations, **3 repeats each**, on all 20 questions (900 generation calls). Retrieve once per retriever and question, cache the chunks, and reuse them across prompts and repeats. Run generation with 8 threads. Expect under $1 of API cost and about 5 minutes.

## Metrics

- **Retrieval hit:** the normalised ground truth appears in the normalised text of the 4 retrieved chunks joined together. Normalise as lower case with whitespace collapsed.
- **Rank and MRR:** the position of the first chunk that contains the ground truth (1 to 4), reciprocal rank 0 if none.
- **Exact answer (strict):** the normalised ground truth appears in the normalised model answer text.
- **Answer rate when retrieved:** exact answer, restricted to questions with a retrieval hit. State the denominator every time (usually 16 of 20).
- **Loose answer (a check on the strict metric):** every number in the ground truth (`\d+(\.\d+)?`, commas removed) appears among the numbers in the answer. This credits correct answers that are worded differently. It can also credit the right number in the wrong context, so label it as a sanity check, never as the headline.
- **Cost and speed:** retrieval ms, generation ms, input and output tokens (from `usage_metadata` via a callback), and cost at gpt-4o-mini list price ($0.15 per million input tokens, $0.60 per million output tokens). Say that the prices are an assumption.

## The comparison path

Measure each change against the step before it:

1. Baseline: R0 + G0
2. + hybrid search: R2 + G0
3. + cross-encoder re-rank: R3 + G0
4. + structured answer: R3 + G1
5. + `PROMPT_V2` instead of the short prompt: R3 + G2

For each step report the retrieval hit rate, the exact answer rate (mean over the 3 repeats of the per-question fraction right), and the change from the previous step with a **paired bootstrap 95% interval over the 20 questions** (10,000 resamples, seed 0). Also give the total change from baseline to final. A change whose interval includes 0 must be described as not distinguishable from noise.

Also report:

- The full 5 × 3 heatmap of exact answer rate, so interactions are visible (for example, whether the structured answer helps more when retrieval is good).
- Per-question flips for each step: a question counts as right if at least 2 of the 3 repeats were right. List the questions each step fixed and broke.
- The ceiling: how many questions at least one retriever finds, and which questions none finds.
- Cost and speed of baseline against final.
- The strict against loose comparison table.

## Outputs

Write into `analysis/`:

- `ablation_raw.csv` (one row per retriever, prompt, repeat, question)
- `ablation_summary.csv`, `step_gains.csv`, `flips.csv`, `strict_vs_loose.csv`, `run_info.json`
- `chart_retrieval.png`, `chart_heatmap.png`, `chart_path.png` (labels must not overlap; check each image)
- `findings.md`: the written conclusions, structured as: setup, headline table, step-by-step table with intervals, one section per change (what it did, evidence, caveat), where we stop (ceiling), limits, and a suggested slide outline. Every number in it must trace to the CSVs.

Keep `Analysis_Ablation.ipynb` runnable top to bottom locally and in Colab (same key and index path logic as the main notebook). In the main notebook, keep the summary table and the section 8 and 9 text consistent with `findings.md`.

## Writing rules for the findings

- Lead with what changed and by how much, then the evidence, then the caveat.
- Name the denominator for every percentage (all 20 questions, or the 16 retrieved).
- Say plainly when a component did not help (for example, BM25 alone matching or beating the merge, or `PROMPT_V2` adding nothing over the short prompt).
- State that the strict metric rewards quoting the source word for word, so part of the structured-answer gain is format fidelity. Show the loose metric next to it.
- Do not claim causes you did not test. Mark explanations as "our read" when they are interpretation.
- Limits to state: 20 questions (one question is 5 points), ground truth is a verbatim phrase, no human grading, temperature 0 here against 0.2 in earlier runs, latency measured on CPU, prices assumed.
- Plain language, short sentences, no filler. Define BM25, reciprocal rank fusion, and cross-encoder once, in a clause.

## Reference results (for sanity checking a re-run)

From the run on 2026-12-15. A re-run should land within about one question (5 points) on answer rates. Retrieval numbers should repeat exactly.

| Retriever | Retrieval hit | MRR |
|---|---|---|
| R0 | 45% | 0.34 |
| R1 | 65% | 0.48 |
| R2 | 60% | 0.47 |
| R3 | 80% | 0.60 |
| R4 | 65% | 0.54 |

Exact answer rate (mean of 3 runs): R0 40/42/35% for G0/G1/G2; R1 55/70/55%; R2 50/50/45%; R3 53/72/73%; R4 53/65/52%. Baseline to final (G1): 40% to 72%, 95% interval of the change +13 to +52 points. Four questions are never retrieved by any retriever (CO2 and CH4 concentration in 2019, SR1.5 net-zero timing, the 1-in-50-year hot extremes factor).

If a re-run differs by more than that, check first: the index was rebuilt with different chunks, the question file changed, the model or temperature changed, or a retriever setting (candidate count 20, weights 0.5 and 0.5) drifted. Report the difference; do not adjust the code to match the old numbers.

## Environment notes

- Windows with Smart App Control on blocks unsigned native modules (`faiss`, `regex`, `sklearn`). It was turned off on Oz's machine. On a machine where it blocks imports, run in Colab instead.
- Embedding the corpus on CPU takes 20 to 40 minutes the first time. Load the saved index afterwards.
- `show_progress=False` on the embeddings avoids notebook widget errors in Cursor.
- Do not commit `.env`, `data/`, or the API key. Do not change git config. Commit and push only when asked.

## Definition of done

1. `Analysis_Ablation.ipynb` runs end to end and writes every file listed above.
2. `findings.md` contains no number that is absent from the CSVs.
3. Every chart has been opened and checked for overlapping or cut-off labels.
4. Strict and loose metrics, and the 20 and 16 denominators, are all stated.
5. The reply to the user lists what was run, the headline result, and anything that did not replicate.
