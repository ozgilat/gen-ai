"""Rerun the ablation on two question sets: the 20 hand-written ones and the generated ones.

Retrievers: R0 dense, R1 BM25, R2 hybrid 0.5/0.5, R3 hybrid + re-rank (final),
            R4 dense-20 + re-rank, R5 hybrid with BM25 weight 0.7, re-rank only the top 8.
Prompts:    G0 free text, G1 structured short prompt (G2 PROMPT_V2 only on R3).
Outputs go to analysis/generated/.   Run from the repo root:  python analysis/ablation_generated.py
"""
import json
import os
import pickle
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from dotenv import find_dotenv, load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(find_dotenv(), override=True)
OUT = Path("analysis/generated"); OUT.mkdir(parents=True, exist_ok=True)
REPEATS = 2
TOP_K, CAND_K = 4, 20
PRICE_IN, PRICE_OUT = 0.15 / 1e6, 0.60 / 1e6
norm = lambda t: re.sub(r"\s+", " ", str(t)).lower().strip()

# ---------------------------------------------------------------- data
documents = pickle.load(open("data/chunks.pkl", "rb"))
sets = {
    "hand": pd.read_csv("questions.csv")[["question", "ground_truth"]],
    "generated": pd.read_csv("analysis/generated_questions.csv")[["question", "ground_truth"]],
}
questions = pd.concat([d.assign(set=k) for k, d in sets.items()], ignore_index=True)
print({k: len(v) for k, v in sets.items()}, flush=True)

# ---------------------------------------------------------------- retrievers
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": DEVICE},
                            encode_kwargs={"batch_size": 128, "normalize_embeddings": True})
vs = FAISS.load_local("data/faiss_index", emb, allow_dangerous_deserialization=True)
bm25 = BM25Retriever.from_documents(documents, k=CAND_K, preprocess_func=lambda t: re.findall(r"\w+", t.lower()))
dense4 = vs.as_retriever(search_kwargs={"k": TOP_K})
dense20 = vs.as_retriever(search_kwargs={"k": CAND_K})
hybrid = EnsembleRetriever(retrievers=[bm25, dense20], weights=[0.5, 0.5])
ce = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", model_kwargs={"device": DEVICE})
reranker = CrossEncoderReranker(model=ce, top_n=TOP_K)

def rrf(lists, weights, c=60):
    score, keep = {}, {}
    for docs, w in zip(lists, weights):
        for r, d in enumerate(docs, 1):
            score[d.page_content] = score.get(d.page_content, 0.0) + w / (r + c)
            keep.setdefault(d.page_content, d)
    return [keep[k] for k in sorted(score, key=score.get, reverse=True)]

def r5(q):
    merged = rrf([bm25.invoke(q), dense20.invoke(q)], [0.7, 0.3])[:8]
    s = ce.score([(q, d.page_content) for d in merged])
    return [d for _, d in sorted(zip(s, merged), key=lambda x: -x[0])][:TOP_K]

RET = {
    "R0 dense top-4 (baseline)": lambda q: dense4.invoke(q),
    "R1 BM25 only": lambda q: bm25.invoke(q)[:TOP_K],
    "R2 hybrid (BM25+dense)": lambda q: hybrid.invoke(q)[:TOP_K],
    "R3 hybrid + cross-encoder (final)": lambda q: ContextualCompressionRetriever(base_retriever=hybrid, base_compressor=reranker).invoke(q),
    "R4 dense-20 + cross-encoder": lambda q: ContextualCompressionRetriever(base_retriever=dense20, base_compressor=reranker).invoke(q),
    "R5 BM25-weighted 0.7, re-rank top 8": r5,
}
RN = list(RET)

cache, rrows = {}, []
for rn, fn in RET.items():
    fn(questions.question[0])  # warm-up
    for qi, row in questions.iterrows():
        t = time.perf_counter(); docs = fn(row.question); ms = (time.perf_counter() - t) * 1000
        cache[(rn, qi)] = docs
        gt = norm(row.ground_truth)
        rank = next((i for i, d in enumerate(docs, 1) if gt in norm(d.page_content)), None)
        rrows.append({"set": row.set, "retriever": rn, "qi": qi, "hit": gt in norm(" ".join(d.page_content for d in docs)),
                      "rank": rank, "rr": 1 / rank if rank else 0.0, "retrieval_ms": ms})
    print("retrieved", rn, flush=True)
retr = pd.DataFrame(rrows)
retr.to_csv(OUT / "retrieval.csv", index=False)

# ---------------------------------------------------------------- generation
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=5)
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a climate-science assistant answering strictly from the provided IPCC excerpts. "
               "Cite the excerpts you use as [1], [2], ... If the excerpts do not contain the answer, say so."),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")])
PROMPT_V2 = ChatPromptTemplate.from_messages([
    ("system",
     "You answer climate-science questions using only the numbered IPCC excerpts provided.\n"
     "1) In `reasoning`, go through each excerpt and note any that state the quantity asked about, with its exact value, range, period and report.\n"
     "2) If excerpts disagree, prefer the one whose period and report match the question.\n"
     "3) Write `answer` copying numbers, units and bracketed ranges exactly. Do not round or paraphrase them.\n"
     "4) List the excerpt numbers you used in `citations`.\n"
     "If no excerpt states the answer, set found=false and leave answer empty. Never use outside knowledge."),
    ("human", "Excerpts:\n{context}\n\nQuestion: {question}")])

class CitedAnswer(BaseModel):
    reasoning: str = Field(description="Private notes: for each excerpt, does it state the quantity asked about? Give its exact value, range, period and report. Not shown to the user.")
    found: bool = Field(description="True only if an excerpt states the answer.")
    answer: str = Field(description="One or two sentences. Copy numbers, units and bracketed ranges exactly as written, e.g. '0.20 [0.15 to 0.25] m'. Empty if found is false.")
    citations: List[int] = Field(description="Numbers of the excerpts the answer relies on, e.g. [1, 3].")

CH = {"G0 free text": PROMPT | llm | StrOutputParser(),
      "G1 structured, short prompt": PROMPT | llm.with_structured_output(CitedAnswer),
      "G2 structured, PROMPT_V2": PROMPT_V2 | llm.with_structured_output(CitedAnswer)}

def fmt(docs):
    return "\n---\n".join(f"[{i}] ({Path(d.metadata['source']).name}, p.{d.metadata.get('page', 0) + 1})\n{d.page_content[:1000]}"
                          for i, d in enumerate(docs, 1))

def render(out, docs):
    if isinstance(out, str):
        return out
    if not out.found:
        return "The provided excerpts do not contain the answer."
    src = "; ".join(f"[{i}] {Path(docs[i - 1].metadata['source']).name} p.{docs[i - 1].metadata.get('page', 0) + 1}"
                    for i in out.citations if 1 <= i <= len(docs))
    return f"{out.answer}\nSources: {src}"

class Usage(BaseCallbackHandler):
    def __init__(self): self.i = self.o = 0
    def on_llm_end(self, response, **kw):
        for g in response.generations:
            for x in g:
                u = getattr(getattr(x, "message", None), "usage_metadata", None) or {}
                self.i += u.get("input_tokens", 0); self.o += u.get("output_tokens", 0)

combos = [(r, p) for r in RN for p in list(CH)[:2]] + [("R3 hybrid + cross-encoder (final)", "G2 structured, PROMPT_V2")]
jobs = [(r, p, rep, qi) for r, p in combos for rep in range(REPEATS) for qi in range(len(questions))]
print(len(jobs), "generation calls", flush=True)
lock, done = threading.Lock(), [0]

def run(job):
    r, p, rep, qi = job
    docs, u = cache[(r, qi)], Usage()
    t = time.perf_counter()
    out = CH[p].invoke({"context": fmt(docs), "question": questions.question[qi]}, config={"callbacks": [u]})
    ms = (time.perf_counter() - t) * 1000
    text = render(out, docs)
    with lock:
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"{done[0]}/{len(jobs)}", flush=True)
    return {"retriever": r, "prompt": p, "repeat": rep, "qi": qi, "answer": text,
            "ok": norm(questions.ground_truth[qi]) in norm(text), "gen_ms": ms,
            "cost_usd": u.i * PRICE_IN + u.o * PRICE_OUT, "tokens_in": u.i}

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as pool:
    gen = pd.DataFrame(list(pool.map(run, jobs)))
print(f"generation {time.perf_counter() - t0:.0f}s", flush=True)

raw = gen.merge(retr[["retriever", "qi", "set", "hit", "rank"]], on=["retriever", "qi"])
raw["question"] = raw.qi.map(questions.question); raw["ground_truth"] = raw.qi.map(questions.ground_truth)
nums = lambda t: re.findall(r"\d+(?:\.\d+)?", str(t).replace(",", ""))
raw["ok_loose"] = [all(n in nums(a) for n in nums(g)) if nums(g) else o
                   for a, g, o in zip(raw.answer, raw.ground_truth, raw.ok)]
raw.to_csv(OUT / "raw.csv", index=False)

# ---------------------------------------------------------------- summary
rows = []
for s in ["hand", "generated"]:
    for r, p in combos:
        d = raw[(raw.set == s) & (raw.retriever == r) & (raw.prompt == p)]
        rr = retr[(retr.set == s) & (retr.retriever == r)]
        rows.append({"set": s, "n": rr.shape[0], "retriever": r, "prompt": p,
                     "hit_rate": rr.hit.mean(), "mrr": rr.rr.mean(), "retrieval_ms": rr.retrieval_ms.mean(),
                     "answer_rate": d.groupby("repeat").ok.mean().mean(), "answer_loose": d.groupby("repeat").ok_loose.mean().mean(),
                     "cost_per_100": d.cost_usd.mean() * 100, "gen_ms": d.gen_ms.mean()})
summ = pd.DataFrame(rows).round(3)
summ.to_csv(OUT / "summary.csv", index=False)

# change path with bootstrap CIs (per-question answer rate averaged over repeats)
PATH = [("Baseline", RN[0], "G0 free text"), ("+ hybrid", RN[2], "G0 free text"),
        ("+ re-rank (final retriever)", RN[3], "G0 free text"), ("+ structured answer", RN[3], "G1 structured, short prompt"),
        ("+ PROMPT_V2 instead", RN[3], "G2 structured, PROMPT_V2")]
rng = np.random.default_rng(0)
def pq(s, r, p):
    d = raw[(raw.set == s) & (raw.retriever == r) & (raw.prompt == p)]
    return d.groupby("qi").ok.mean().sort_index().values
def ph(s, r):
    return retr[(retr.set == s) & (retr.retriever == r)].sort_values("qi").hit.astype(float).values
def ci(diff):
    m = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])
prow = []
for s in ["hand", "generated"]:
    for k, (lab, r, p) in enumerate(PATH):
        a, h = pq(s, r, p), ph(s, r)
        row = {"set": s, "step": lab, "retrieval_hit": h.mean(), "answer_rate": a.mean()}
        if k:
            _, pr, pp = PATH[k - 1]
            lo, hi = ci(a - pq(s, pr, pp)); row.update(d_answer=(a - pq(s, pr, pp)).mean(), lo=lo, hi=hi)
        prow.append(row)
    a0 = pq(s, *PATH[0][1:]); a1 = pq(s, *PATH[3][1:]); lo, hi = ci(a1 - a0)
    prow.append({"set": s, "step": "TOTAL baseline -> final (short prompt)", "retrieval_hit": ph(s, PATH[3][1]).mean(),
                 "answer_rate": a1.mean(), "d_answer": (a1 - a0).mean(), "lo": lo, "hi": hi})
path = pd.DataFrame(prow).round(3)
path.to_csv(OUT / "path.csv", index=False)
json.dump({"questions": {k: len(v) for k, v in sets.items()}, "repeats": REPEATS}, open(OUT / "run_info.json", "w"))
pd.set_option("display.width", 250, "display.max_colwidth", 60)
print(summ[["set", "retriever", "prompt", "hit_rate", "answer_rate", "answer_loose", "retrieval_ms", "cost_per_100"]].to_string(index=False))
print(path.to_string(index=False))
