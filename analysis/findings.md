# What each change bought us: findings

Source: `Analysis_Ablation.ipynb`. All numbers come from that run (20 questions, `gpt-4o-mini` at temperature 0, 3 runs per combination, 900 generation calls). Raw data: `ablation_raw.csv`. Per-combination table: `ablation_summary.csv`.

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

## Where we stop

- 16 of the 20 questions are retrieved by at least one of the five retrievers. The final retriever already finds all 16, so 80% is the ceiling for any change that only touches generation.
- The four questions no retriever finds: CO2 concentration in 2019, methane concentration in 2019, SR1.5 net-zero timing, and the 1-in-50-year hot extremes factor. A different chunk size, or a query rewrite, would be the next thing to try.
- The final pipeline reaches 72% to 73% exact, close to that ceiling.

## Limits to state on the slides

- 20 questions: one question is 5 points. Intervals are wide.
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
8. Limits and next steps.
