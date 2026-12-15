# Prompt: presentation for the RAG improvements (Rafael and Oz)

Use this prompt to build or rebuild the deck. It is self-contained. Run `prompts/final_analysis_prompt.md` first if `analysis/` is missing or out of date.

---

## Goal

Build a PowerPoint deck (`presentation/RAG_Rafael_Oz.pptx`) that tells a two-person course team's story: what we changed in a RAG system over IPCC climate reports, why, and what each change was worth compared with the original pipeline.

- **Audience:** the GenAI course lecturer and classmates. They know what RAG is. Explain BM25, reciprocal rank fusion, and cross-encoder in a short clause the first time they appear.
- **Length:** 16 slides, for 15 to 20 minutes. Leave questions for the end.
- **Presenters:** Rafael presents retrieval, Oz presents answer generation. Put both names on the title slide and tag each section with its presenter.
- **Tone:** direct and honest. Show what did not help as a finding, not as an apology.

## Source of truth

Read every number from these files. Never type a number from memory, and never round in a way that changes the message.

- `analysis/findings.md`: conclusions, caveats, slide outline.
- `analysis/step_gains.csv`: the step-by-step path and bootstrap intervals.
- `analysis/ablation_summary.csv`: all 15 retriever and prompt combinations, cost and speed.
- `analysis/strict_vs_loose.csv`: the strict against loose metric table.
- `analysis/flips.csv`: which questions each step fixed or broke.
- `analysis/generated/path.csv` and `summary.csv`: the rerun on 100 generated questions, including the lighter retriever (R5). `analysis/generated_questions.csv` holds the questions.
- `analysis/chart_*.png`: reference renderings of the charts (rebuild charts natively, see below).

If `findings.md` and the CSVs disagree, the CSVs win; report the disagreement to the user.

Reference numbers from the 2026-12-15 run, to check your reading of the files:

- Retrieval hit: baseline 45%, BM25 alone 65%, hybrid 60%, dense + re-rank 65%, hybrid + re-rank 80%.
- Exact answer: baseline 40%, + hybrid 50%, + re-rank 53%, + structured answer 72%, + `PROMPT_V2` 73%.
- Baseline to final: 40% to 72%, 95% interval of the change +13 to +52 points.
- Cost and speed, baseline against final: retrieval 24 ms against 1,266 ms (CPU), generation 1.4 s against 1.7 s, $0.021 against $0.026 per 100 queries, input tokens 1,169 against 1,350.

## Honesty rules (these override style preferences)

1. Name the denominator on any percentage: all 20 questions, or the 16 where the right chunk was retrieved. Never put 94% next to 73% without saying they have different denominators.
2. Show intervals or say "not distinguishable from noise" for any step whose interval includes 0 (re-rank alone, `PROMPT_V2`).
3. Say that the exact-answer metric requires the phrase word for word, so part of the structured-answer gain is the model quoting the source in the source's format. Show the loose-metric figure next to it.
4. Say that BM25 alone (65%) matched or beat the equal-weight merge (60%). The re-ranker's value depends on BM25 supplying the candidates.
5. State the limits: 20 questions (one is 5 points), no human grading, temperature 0, latency on CPU, prices assumed.
6. Do not attribute the early "55%" figure to the baseline. It was measured on Rafael's retriever. The original pipeline scores 40%.

## Slide plan

One message per slide. Titles are short, sentence case, and end with no period.

1. **Title (dark).** "Making a climate-science RAG answer better". Subtitle: "Assignment 05, GenAI. Retrieval by Rafael, answer generation by Oz." Line: "IPCC AR5, AR6 and SR1.5 reports, 127 PDFs, 84,481 text chunks". Two pills: "Retrieval: Rafael" and "Generation: Oz".
2. **"Correct answers nearly doubled".** Two large stat cards: right passage retrieved 45% to 80% (+35 points, 7 more questions), exact answer 40% to 72% (+32 points, interval +13 to +52). Footnote: 20 hand-written questions, `gpt-4o-mini`, average of 3 runs.
3. **"One baseline, one yardstick".** A four-box flow of the original pipeline (question, dense search top 4, free-text prompt, answer). Three cards: retrieval hit (the answer phrase is in the 4 retrieved chunks), exact answer (the phrase appears word for word in the answer), the 20 questions (ground truth copied from the reports).
4. **"Rafael: from one search to two stages".** A "Before" row (question, dense search top 4, 4 passages to the model) above an "After" row (question, BM25 top 20 and dense top 20, merged by reciprocal rank fusion, re-scored by a cross-encoder, top 4). Three short cards: what BM25, the merge, and the cross-encoder each add. Say that the chunks, index, and number of passages sent to the model are unchanged.
4b. **"Same question, different passages".** The sea-level question (1901 to 2018, ground truth 0.20 [0.15 to 0.25] m). Left: the 4 passages the baseline retrieved (file, page, a few words each; its best is AR5's 1901 to 2010 figure, 0.19 m, the wrong period). Right: the 4 the final retriever returned, with the AR6 Technical Summary Box TS.4 passage holding the exact answer at rank 1 and highlighted. Take passages from `rag_results.csv` and `rag_results_improved.csv` (`retrieved_segments`) and ranks from `ablation_raw.csv`; do not describe a passage beyond its stored text.
5. **"The re-ranker did the heavy lifting".** Native bar chart of retrieval hit by retriever (R0, R1, R2, R4, R3), final retriever highlighted. Right column: four short notes (BM25 alone 65%, merge 60%, re-ranking dense only 65%, final 80%).
6. **"Oz: make the answer checkable".** Four cards for the `CitedAnswer` fields (`reasoning`, `found`, `answer`, `citations`) with one line each. A before and after example for "By how much did global mean sea level rise between 1901 and 2018?", using the real strings from `ablation_raw.csv`: free text "…increased by 0.20 meters (20 centimeters)… range of 0.15 to 0.25 meters" (counted wrong by the exact check); structured "…rose by 0.20 [0.15 to 0.25] m…" with its sources (counted right). Note: the field descriptions are sent to the model as the schema.
7. **"Answers rose from 40% to 73%".** Native clustered bar chart over the five path steps, two series (right chunk retrieved, exact answer), data labels. Side list of the exact-answer change per step with its owner: hybrid +10 and re-rank +3 (Rafael), structured answer +18 and `PROMPT_V2` +2 (Oz). Mark the steps whose interval includes 0.
8. **"Better retrieval unlocks better prompts".** The 5 × 3 table of exact answer rate, cells shaded by value, final row marked. Takeaway: the structured answer adds +18 on the final retriever, +15 on BM25, +12 on dense + re-rank, and about 0 to +2 on the weak retrievers.
9. **"What did not help".** Three cards, each a finding: BM25 alone 65% against the merge 60%; `PROMPT_V2` +2 points with an interval spanning 0, about 16% more cost, and 10 points lower on the 100 generated questions; the structured answer on a numbers-only check 73% against 75%, so most of its gain is wording and sourcing.
9b. **"Holds on 100 generated questions".** Same chart and delta list as slide 7, from `analysis/generated/path.csv`: retrieval 49% to 85%, exact answer 27% to 55%, whole change +28 points (+18 to +38). Flag the structured answer's interval touching 0 and `PROMPT_V2` as worse (-10). Footnote: questions are LLM-written from random passages, 2 runs each, and favour BM25.
10. **"The price of the gain".** Baseline against final for retrieval time, generation time, input tokens, and cost per 100 queries, with the change. Note that the re-ranker runs on CPU here and that the cost uses assumed list prices.
10b. **"Same quality in half the time" (Rafael).** The lighter retriever (BM25 weight 0.7, dense 0.3, re-rank only the top 8 instead of about 40) against the current final, on both question sets: retrieval hit, exact answer, retrieval time. Say the answers are equal within noise and that the headline figures in the deck use the earlier retriever.
10c. **"Chunk size: 1000 is about right" (Rafael).** Clustered bar chart of the lighter retriever's retrieval hit by chunk size (500, 750, 1000, 1500, 2000) on both question sets, from `analysis/chunking/summary.csv`, with three notes (500 to 1000 equivalent, 1500 and up worse because MiniLM reads about 1,000 characters, dense alone gains from small chunks). State that the model always gets about 4,000 characters.
10d. **"Rafael's extras on new questions" (Rafael).** Table of the six variants in `analysis/rafael_additions/summary.csv` (retrieved and exact answer on both sets, cost per 100 queries). Callout: none is a reliable gain on questions it was not tuned on; neighbours triple the text and double the cost.
11. **"Limits and next steps" (dark).** Left: the limits from the honesty rules, in short lines (including that the generated questions favour BM25). Right: the ceiling (16 of 20 hand-written questions are findable; 4 are not found by any retriever, name them), and next steps (ship the lighter retriever, try other chunk sizes or query rewriting for the 4 misses, add more questions and hand-grade).

Add speaker notes to every slide: two to four sentences, who speaks, and the one number to say aloud.

## Design

- 16:9 (`LAYOUT_16x9`, 10 × 5.625 in). Dark title and closing slides, light content slides.
- Palette chosen for climate and ice: deep teal `0B3C49` (dark backgrounds, titles), ice `EEF3F4` (card fill), teal `1F7A8C` (primary data colour), amber `E8A33D` (the single highlight for the final or best result), grey `9AA8AF` (baselines), ink `10252E` (body text), rust `C8553D` (sparingly, for what did not help). Teal dominates; amber is the accent.
- Fonts: Cambria for titles, Calibri for body and numbers. Both ship with Office.
- Sizes: titles 30 to 36 pt bold; body 14 to 16 pt; card captions 12 pt; stat numbers 48 to 60 pt. Nothing below 12 pt except footnotes at 10 pt.
- Margins 0.5 in. Same title position, size, and alignment on every content slide. Left-align body text; centre only titles on the title slide if at all.
- Motif: rounded cards on an ice fill and round pills for owners and tags. No accent lines under titles, no coloured side stripes, no full-width header or footer bars. Each slide has a visual element (chart, diagram, stat card, or table), not plain bullets.
- Charts: native PowerPoint charts via `addChart`, with a title or none (the slide title carries it), data labels on, grid lines light, one palette across all charts, and the same label font, size, and colour everywhere. The heatmap is a shaded table.
- Slide numbers on, set on the layout. Use layouts (`defineSlideMaster`) for the light and dark frames and fill titles by placeholder.

## Build and check

Tooling on Oz's Windows machine: Node is installed; `pptxgenjs` is not. Install it in a temp folder outside the repo (`npm install pptxgenjs`), write the generator there, and save the deck to `presentation/`. LibreOffice is not installed, but PowerPoint is (`C:\Program Files\Microsoft Office\root\Office16\POWERPNT.EXE`). For visual QA, export each slide to PNG through PowerPoint's COM automation (`Presentation.Export` or `SaveAs` with ppSaveAsPNG), then open every image.

pptxgenjs gotchas to respect: colours are 6-digit hex with no `#`; set the layout before adding slides; use `bullet: true` for lists, never a typed bullet; never share one options object across two `add*` calls; `rectRadius` only works on `ROUNDED_RECTANGLE`; stacked-bar labels cannot use `outEnd`; every text box that is not a placeholder needs `isTextBox: true`; speaker notes go in `addNotes`.

Checks before handing back:

1. Content: dump the slide text and compare every number with the CSVs and `findings.md`. Confirm each percentage has its denominator.
2. Layout: open each exported image. Look first for text that overflows or is cut off, then overlaps, uneven gaps, low contrast, and words broken across lines.
3. Consistency: titles at the same height on all content slides, chart labels identical in style.
4. Notes: every slide has speaker notes.
5. File: the deck opens in PowerPoint without a repair prompt.

## Do not

- Invent numbers, quotes, or results. Do not add HyDE results (it was tried and dropped; no scores were measured).
- Paste the API key, `.env` contents, or file paths from the user's machine on slides.
- Commit or push unless asked. Keep generator scripts and exported PNGs out of the repo, except the final `.pptx`.

## Definition of done

The deck exists at `presentation/RAG_Rafael_Oz.pptx`, all 16 slides pass the checks above, and the reply to the user lists the slide titles, anything in the analysis you could not show honestly in the space available, and the one thing you would change with more time.
