# What each change bought us: findings

Source: `Analysis_Ablation.ipynb`. All numbers below come from that run (20 hand-written questions, `gpt-4o-mini` at temperature 0, 3 runs per combination, 900 generation calls) unless a section says otherwise. Raw data: `ablation_raw.csv`. Per-combination table: `ablation_summary.csv`.

A second run on 100 LLM-generated questions checks whether the conclusions hold; see "Robustness check" below. Its data is in `analysis/generated/`, made by `generate_questions.py` and `ablation_generated.py`.

## Setup

- **Baseline (the original pipeline):** dense embedding search (MiniLM, FAISS), top 4, free-text prompt.
- **Rafael, retrieval:** BM25 and dense search each return 20 candidates, merged with reciprocal rank fusion, then a cross-encoder re-ranks them to the top 4.
- **Oz, generation:** a structured answer (`CitedAnswer`: private reasoning, found, answer, citations), with either a short system prompt (G1) or `PROMPT_V2` (G2).
- **Metrics:**
  - *Retrieval hit* = the ground-truth phrase appears in the 4 retrieved chunks.
  - *Exact answer* = the ground-truth phrase appears verbatim in the model's answer.

## Headline

| | Baseline | Final (hybrid + re-rank + structured answer) |
|---|---|---|
| Right chunk retrieved | 45% | **80%** |
| Exact answer | 40% | **72%** (95% interval of the gain: +13 to +52 points) |
| Retrieval time per query (CPU) | 24 ms | 1,266 ms |
| Generation time per query | 1.4 s | 1.7 s |
| Cost per 100 queries (list price) | $0.021 | $0.026 |

## Step by step, in the order we built it

| Step | Right chunk retrieved | Exact answer | Change in exact answer (95% interval) |
|---|---|---|---|
| Baseline | 45% | 40% | |
| + BM25 hybrid search | 60% | 50% | +10 points (0 to +25) |
| + cross-encoder re-rank | 80% | 53% | +3 points (-13 to +20) |
| + structured answer | 80% | 72% | +18 points (0 to +38) |
| + `PROMPT_V2` instead of the short prompt | 80% | 73% | +2 points (-13 to +17) |

The intervals come from resampling the 20 questions. Only the baseline-to-final change is clearly above noise. Individual steps are suggestive.

## What each change did

**1. Hybrid search (Rafael): helps, but BM25 does the work.**
- BM25 alone retrieves the right chunk for 65% of questions, against 45% for dense search. Questions about specific numbers and report terms match exact words better than they match meaning.
- Our equal-weight merge (60%) did slightly worse than BM25 alone (65%). That is one question out of 20, so we cannot call it a loss, but the merge did not beat its best part.
- Fixed by hybrid search: the carbon-per-1000-GtCO2 question and the Arctic sea-ice question.

**2. Cross-encoder re-rank (Rafael): the biggest retrieval gain.**
- It reads the question together with each of up to 40 candidates and keeps the best 4. Retrieval rose from 60% to 80% (+4 questions).
- Re-ranking needs the BM25 candidates. Re-ranking dense candidates alone reaches only 65%, because the right chunk is often not in the dense top 20.
- Retrieval latency rises from 24 ms to 1.3 s on this CPU-only machine. A GPU, or fewer candidates, would cut that.
- On its own it moved the exact answer only 3 points, because free-text answers hide the gain (see below).

**3. Structured answer (Oz): the biggest answer gain, with a caveat.**
- With the final retriever, exact answers go from 53% to 72%. When the right chunk is retrieved, from 67% to 90%.
- The gain is larger with better retrieval: +18 points on the final retriever, +15 on BM25 only, +12 on dense-20 with re-rank, and about 0 to +2 on the weak retrievers (R0, R2).
- **Caveat.** Much of this is wording. The free-text model usually gives the right facts in its own format. For "1.09 [0.95 to 1.20]" it writes "approximately 1.09°C", which the strict check counts as wrong. The schema tells the model to copy numbers and ranges exactly. Under a looser check (every number in the ground truth appears in the answer), the final retriever scores 73% with free text, 75% with the structured short prompt, and 80% with `PROMPT_V2`. So the structured answer mainly improves how faithfully the model quotes the source. It improves correctness by far less than 18 points.
- The structured answer also makes the model say "the excerpts do not contain the answer" in a machine-readable way, and returns citations with file and page. The metric does not measure either benefit.

**4. `PROMPT_V2` against the short prompt (Oz): no reliable difference.**
- 73% against 72% on the final retriever, and the interval includes zero. It fixed 2 questions and broke 1.
- It is worse than the short prompt on all four other retrievers (R0, R1, R2, R4). Under the looser metric it is the best on the final retriever (80%).
- It costs more: 2.1 s per generation against 1.7 s, and about 16% more cost per query.
- Our read: the schema's field descriptions already carry most of the instructions, so writing them again in the prompt adds little.
- On the 100 generated questions it was worse, not just equal: 9 points below the short prompt, with an interval that excludes zero (see below). We would not ship it.

## Robustness check: 100 generated questions

Twenty questions are few, so we generated 100 more (`generate_questions.py`). For each, the LLM saw one chunk from a randomly chosen report, wrote a question and copied a short numeric answer phrase from the chunk. We kept a question only if the phrase is verbatim in the chunk, contains a digit, is not generic (in at most 12 chunks of the corpus) and a second LLM call confirmed the chunk supports it. We did not read all 100 by hand; in a sample of 18, a few phrases were weak ("80–50%", "decrease steadily over the last 20 years").

Rerun with the same pipeline (`ablation_generated.py`, 2 repeats instead of 3, so the hand-written numbers differ by a few points from the table above).

| Step | Right chunk retrieved | Exact answer | Change in exact answer (95% interval) |
|---|---|---|---|
| Baseline | 49% | 27% | |
| + BM25 hybrid search | 77% | 40% | +13 points (+6 to +21) |
| + cross-encoder re-rank | 85% | 47% | +7 points (+1 to +14) |
| + structured answer | 85% | 55% | +8 points (-2 to +18) |
| + `PROMPT_V2` instead of the short prompt | 85% | 46% | **-10 points (-17 to -2)** |
| **Baseline to final** | | | **+28 points (+18 to +38)** |

On the 20 hand-written questions the same rerun gives 45% to 80% retrieved and 40% to 75% exact.

What holds:
- The ordering and the size of the total gain. The interval for the gain is narrower and clearly above zero on both sets.
- Re-ranking needs the BM25 candidates: dense candidates alone reach 68% retrieved, the hybrid pool 85%.
- BM25 alone (80%) still matches or beats the equal-weight merge (77%).
- The structured answer's gain is positive but its interval still touches zero.

What the larger set changes:
- Hybrid search and re-ranking each show a clear gain, which 20 questions could not show.
- `PROMPT_V2` is worse than the short prompt (46% against 55%).
- The wording caveat is stronger. On the generated set the loose check (all numbers present) gives the final retriever 83% with free text, 78% with the structured short prompt and 74% with `PROMPT_V2`. The strict check says 47%, 55% and 46%. The structured answer wins on quoting the source's exact format, not on getting the number right.
- The generated questions favour keyword search, because the question is written from one chunk and reuses its words. BM25 alone rises from 65% to 80% retrieved. Treat the generated set as a robustness check, not as a replacement.

**A cheaper final retriever (R5).** Merge BM25 and dense candidates with BM25 weighted 0.7 and dense 0.3 (reciprocal rank fusion), then re-rank only the top 8 instead of about 40:

| | Right chunk retrieved | Exact answer (structured) | Retrieval time (CPU) |
|---|---|---|---|
| Hand-written: R3 (current final) | 80% | 75% | 1,403 ms |
| Hand-written: R5 | 80% | 73% | 567 ms |
| Generated: R3 (current final) | 85% | 55% | 1,783 ms |
| Generated: R5 | 82% | 56% | 868 ms |

R5 keeps the quality of R3 within noise at roughly half the retrieval time. An earlier retrieval-only sweep over BM25 weights (not included in the repository) showed the same: a higher BM25 weight helps the merge on its own, and the re-ranker then makes the exact weight matter little. We recommend R5 as the retriever to ship; the main notebook and the headline figures still use R3.

## Chunk size: 1000 characters is about right

Script: `chunking_sweep.py`; data in `analysis/chunking/`. For each size we rebuilt the dense index and BM25 and ran the lighter retriever (R5) with a fixed context budget: k = 4000 / chunk size passages, so the model always sees about 4,000 characters (8, 5, 4, 3 and 2 passages). Answers use the structured short prompt, 2 runs, on the 20 hand-written and 100 generated questions.

| Chunk size (characters) | Passages sent | Right chunk retrieved, hand / generated | Exact answer, hand / generated |
|---|---|---|---|
| 500 | 8 | 80% / 84% | 60% / 58% |
| 750 | 5 | 80% / 81% | 75% / 52% |
| **1000 (current)** | 4 | **80% / 82%** | **75% / 57%** |
| 1500 | 3 | 60% / 75% | 60% / 54% |
| 2000 | 2 | 55% / 66% | 50% / 48% |

- 500 to 1000 characters are equivalent within noise (one hand-written question is 5 points). 1000 is never worse, so we keep it.
- 1500 and 2000 are clearly worse. MiniLM embeds only the first 256 tokens (about 1,000 characters) of a chunk, so for longer chunks the dense search never sees the rest. Fewer passages also means fewer chances to catch the answer.
- Dense search alone does improve with smaller chunks: 49% (1000) to 64% (500) on the generated questions, and 45% to 75% on the hand-written ones. The hybrid is already near its ceiling, so smaller chunks add little to it. A dense-only system would gain from 500-character chunks.
- Smaller chunks cost more retrieval time (500: about 1.0 s against 0.8 s) because BM25 and the index are twice as large.
- Limits: overlap was scaled with size (15%), the context budget is in characters not tokens, and the exact-answer figures on 20 questions move by 5 points per question.

## Rafael's three additions on our questions

Script: `rafael_additions.py`; data in `analysis/rafael_additions/`. Rafael tuned these on 60 questions (and says so); we ran them on our 20 hand-written and 100 generated questions with our own implementation (his code was not available). Base is the assignment's hybrid search plus re-rank with 20 candidates.

| Variant | Retrieved, hand / generated | Exact answer, hand / generated | Text sent, cost per 100 queries |
|---|---|---|---|
| Base | 80% / 85% | 78% / 55% | 3,600 characters, $0.025 |
| 50 candidates | 80% / 84% | 73% / 54% | same |
| Report filter | 85% / 85% | 80% / 53% | same |
| 50 candidates + filter | 85% / 84% | 80% / 55% | same |
| Neighbours (chunk before and after) | 85% / 86% | 70% / 57% | 10,000 characters, $0.052 |
| 50 + filter + neighbours | 90% / 85% | 75% / 61% | 10,000 characters, $0.052 |

(Retrieval for the neighbour rows counts the whole expanded context.)

- **50 candidates:** no gain on either set. Rafael saw 85% to 90% on his generated questions; on ours it is 85% to 84%.
- **Report filter:** applies to 20% of the hand-written and 17% of the generated questions, the ones that name a report. It rescues one hand-written question (interval 0 to +15 points) and changes nothing on the generated set. Cheap and harmless, weak evidence.
- **Neighbours:** triples the text sent and doubles the cost. On the hand-written questions it lowers exact answers (78% to 70%). On the generated ones the full combination gains 5.5 points (interval +1 to +10.5), but on the numbers-only check the gain is 1.5 points, so most of it is wording.
- Conclusion: none of the three is a reliable improvement on questions it was not tuned on. Re-test them on a fresh question set before adopting any.

## Where we stop

- 16 of the 20 questions are retrieved by at least one of the five retrievers. The final retriever already finds all 16, so 80% is the ceiling for any change that only touches generation.
- The four questions no retriever finds: CO2 concentration in 2019, methane concentration in 2019, SR1.5 net-zero timing, and the 1-in-50-year hot extremes factor. A different chunk size, or a query rewrite, would be the next thing to try.
- The final pipeline reaches 72% to 73% exact, close to that ceiling.

## Limits to state on the slides

- 20 hand-written questions: one question is 5 points, and intervals are wide. The 100 generated questions narrow them but favour BM25 and have some weak ground-truth phrases.
- The ground truth is a verbatim phrase, so the metric rewards quoting over paraphrasing. We did not hand-grade answers.
- The loose check can credit an answer that contains the right numbers in the wrong context. It scores 53% for the baseline free-text answer even though only 45% of baseline questions retrieve the right chunk.
- Temperature 0 was used here. The earlier runs in the main notebook used 0.2, so their numbers (55% to 75%) differ slightly.
- Latency was measured on a CPU laptop. Cost uses `gpt-4o-mini` list prices, which we assumed.

## Suggested slide outline

1. The problem and the baseline (original pipeline, 45% retrieval, 40% answers).
2. What we changed, and why (one slide for retrieval, one for generation).
3. Retrieval results: `chart_retrieval.png`.
4. Answer results, step by step: `chart_path.png`.
5. Interaction between the two changes: `chart_heatmap.png` (structured answers help most when retrieval is good).
6. The cost: time and money per query.
7. What did not help: `PROMPT_V2`, the equal-weight merge on its own.
8. Robustness check on 100 generated questions.
9. A cheaper retriever (BM25 weight 0.7, re-rank the top 8).
10. Chunk size: 1000 characters is about right.
11. Rafael's extras on held-out questions.
12. Limits and next steps.
