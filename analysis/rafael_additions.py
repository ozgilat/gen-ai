"""Test Rafael's three additions on our questions (20 hand-written + 100 generated).

Base: the assignment's hybrid + re-rank (equal-weight merge of BM25 and dense, re-rank, keep 4).
  more candidates : 50 per search instead of 20 before re-ranking
  report filter   : if the question names a report (AR5, AR6, SR1.5, working group), search only those files
  neighbours      : send each retrieved chunk together with the chunk before and after it
Variants: A base | B 50 candidates | C report filter | D 50 + filter | A+nbr | D+nbr.
Generation: structured short prompt, 2 repeats, gpt-4o-mini temperature 0.
Our own implementation of the filter and the neighbours (Rafael's code was not available to us).

Outputs: analysis/rafael_additions/{retrieval,raw,summary,path}.csv. Run from the repo root.
"""
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from dotenv import find_dotenv, load_dotenv
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(find_dotenv(), override=True)
OUT = Path("analysis/rafael_additions"); OUT.mkdir(parents=True, exist_ok=True)
REPEATS = 2
PRICE_IN, PRICE_OUT = 0.15 / 1e6, 0.60 / 1e6
norm = lambda t: re.sub(r"\s+", " ", str(t)).lower().strip()
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
fname = lambda d: Path(d.metadata["source"]).name

documents = pickle.load(open("data/chunks.pkl", "rb"))
pos = {(d.metadata["source"], d.metadata["page"], d.page_content): i for i, d in enumerate(documents)}
questions = pd.concat([
    pd.read_csv("questions.csv")[["question", "ground_truth"]].assign(set="hand"),
    pd.read_csv("analysis/generated_questions.csv")[["question", "ground_truth"]].assign(set="generated"),
], ignore_index=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": DEVICE},
                            encode_kwargs={"batch_size": 128, "normalize_embeddings": True})
vs = FAISS.load_local("data/faiss_index", emb, allow_dangerous_deserialization=True)
tok = lambda t: re.findall(r"\w+", t.lower())
bm25_all = BM25Retriever.from_documents(documents, k=50, preprocess_func=tok)
ce = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", model_kwargs={"device": DEVICE})
log("ready", len(documents), "chunks")

# ---------------------------------------------------------------- report scope
WG = {"I": "I", "1": "I", "II": "II", "2": "II", "III": "III", "3": "III"}
AR6_PREFIX = {"I": ["IPCC_AR6_WGI_"], "II": ["IPCC_AR6_WGII_"], "III": ["IPCC_AR6_WGIII_"]}
AR5_PREFIX = {"I": ["WG1AR5_"], "II": ["WGIIAR5"], "III": ["ipcc_wg3_ar5"]}

def scope(q):
    """Return a tuple of filename prefixes, or None if the question does not clearly name one report family."""
    if re.search(r"\bSR\s?1\.5\b|\bSR15\b|Special Report on Global Warming of 1\.5", q, re.I):
        return ("SR15",)
    ar6, ar5 = re.search(r"\bAR\s?6\b", q), re.search(r"\bAR\s?5\b", q)
    if bool(ar6) == bool(ar5):
        return ("IPCC_AR6_SYR",) if re.search(r"synthesis report", q, re.I) else None
    m = re.search(r"\bWG\s?(III|II|I|3|2|1)\b|Working Group (III|II|I)\b", q)
    wg = WG[m.group(1) or m.group(2)] if m else None
    table = AR6_PREFIX if ar6 else AR5_PREFIX
    if wg:
        return tuple(table[wg])
    return tuple(p for v in table.values() for p in v) + (("IPCC_AR6_SYR",) if ar6 else ())

questions["scope"] = questions.question.map(scope).astype(object)
SCOPES = [s if isinstance(s, tuple) else None for s in questions.scope]  # a Series would turn None into NaN
cov = questions.groupby("set").scope.apply(lambda s: s.notna().mean())
log("questions with a report filter:", cov.round(2).to_dict())

_bm25_cache = {}
def bm25_for(sc):
    if sc is None:
        return bm25_all
    if sc not in _bm25_cache:
        sub = [d for d in documents if fname(d).startswith(sc)]
        _bm25_cache[sc] = BM25Retriever.from_documents(sub, k=50, preprocess_func=tok)
    return _bm25_cache[sc]

def rrf(lists, weights, c=60):
    score, keep = {}, {}
    for docs, w in zip(lists, weights):
        for r, d in enumerate(docs, 1):
            score[d.page_content] = score.get(d.page_content, 0.0) + w / (r + c)
            keep.setdefault(d.page_content, d)
    return [keep[k] for k in sorted(score, key=score.get, reverse=True)]

def retrieve(q, sc, cands):
    b = bm25_for(sc).invoke(q)[:cands]
    if sc is None:
        d = vs.similarity_search(q, k=cands)
    else:
        d = vs.similarity_search(q, k=cands, filter=lambda m: Path(m["source"]).name.startswith(sc), fetch_k=40000)
    merged = rrf([b, d], [0.5, 0.5])
    s = ce.score([(q, x.page_content) for x in merged])
    return [x for _, x in sorted(zip(s, merged), key=lambda z: -z[0])][:4]

def with_neighbours(docs):
    idx, seen = [], set()
    for d in docs:
        i = pos.get((d.metadata["source"], d.metadata["page"], d.page_content))
        if i is None:
            idx.append(None); continue
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(documents) and documents[j].metadata["source"] == d.metadata["source"] and j not in seen:
                seen.add(j); idx.append(j)
    return [documents[j] for j in idx if j is not None]

VARIANTS = {  # name: (candidates, filter, neighbours)
    "A base (20 candidates)": (20, False, False),
    "B 50 candidates": (50, False, False),
    "C report filter": (20, True, False),
    "D 50 candidates + filter": (50, True, False),
    "A + neighbours": (20, False, True),
    "D + neighbours": (50, True, True),
}

# ---------------------------------------------------------------- retrieval
CACHE = Path("data/rafael_cache.pkl")
cache = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
rrows = {}
for name in ["C report filter", "A base (20 candidates)", "D 50 candidates + filter", "B 50 candidates"]:
    cands, filt, _ = VARIANTS[name]
    if (name, 0) in cache:
        log("cached", name); continue
    for qi, row in questions.iterrows():
        cache[(name, qi)] = retrieve(row.question, SCOPES[qi] if filt else None, cands)
    pickle.dump(cache, open(CACHE, "wb"))
    log("retrieved", name)

def hit_of(docs, gt):
    return norm(gt) in norm(" ".join(d.page_content for d in docs))

for name, (cands, filt, nbr) in VARIANTS.items():
    base = {(False, 20): "A base (20 candidates)", (False, 50): "B 50 candidates",
            (True, 20): "C report filter", (True, 50): "D 50 candidates + filter"}[(filt, cands)]
    for qi, row in questions.iterrows():
        docs = cache[(base, qi)]
        ctx = with_neighbours(docs) if nbr else docs
        cache[(name, qi)] = ctx
        rrows[(name, qi)] = {"variant": name, "qi": qi, "set": row.set, "has_filter": SCOPES[qi] is not None,
                             "hit4": hit_of(docs, row.ground_truth), "hit_context": hit_of(ctx, row.ground_truth),
                             "context_chars": sum(len(d.page_content) for d in ctx)}
retr = pd.DataFrame(rrows.values())
retr.to_csv(OUT / "retrieval.csv", index=False)
print(retr.groupby(["variant", "set"])[["hit4", "hit_context"]].mean().unstack().round(3).to_string(), flush=True)

# ---------------------------------------------------------------- generation
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=5)
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a climate-science assistant answering strictly from the provided IPCC excerpts. "
               "Cite the excerpts you use as [1], [2], ... If the excerpts do not contain the answer, say so."),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")])

class CitedAnswer(BaseModel):
    reasoning: str = Field(description="Private notes: for each excerpt, does it state the quantity asked about? Give its exact value, range, period and report. Not shown to the user.")
    found: bool = Field(description="True only if an excerpt states the answer.")
    answer: str = Field(description="One or two sentences. Copy numbers, units and bracketed ranges exactly as written, e.g. '0.20 [0.15 to 0.25] m'. Empty if found is false.")
    citations: List[int] = Field(description="Numbers of the excerpts the answer relies on, e.g. [1, 3].")

chain = PROMPT | llm.with_structured_output(CitedAnswer)
fmt = lambda docs: "\n---\n".join(f"[{i}] ({fname(d)}, p.{d.metadata.get('page', 0) + 1})\n{d.page_content}" for i, d in enumerate(docs, 1))

def render(out, docs):
    if not out.found:
        return "The provided excerpts do not contain the answer."
    src = "; ".join(f"[{i}] {fname(docs[i - 1])} p.{docs[i - 1].metadata.get('page', 0) + 1}" for i in out.citations if 1 <= i <= len(docs))
    return f"{out.answer}\nSources: {src}"

class Usage(BaseCallbackHandler):
    def __init__(self): self.i = self.o = 0
    def on_llm_end(self, response, **kw):
        for g in response.generations:
            for x in g:
                u = getattr(getattr(x, "message", None), "usage_metadata", None) or {}
                self.i += u.get("input_tokens", 0); self.o += u.get("output_tokens", 0)

def run(job):
    v, rep, qi = job
    docs, u = cache[(v, qi)], Usage()
    out = chain.invoke({"context": fmt(docs), "question": questions.question[qi]}, config={"callbacks": [u]})
    text = render(out, docs)
    return {"variant": v, "repeat": rep, "qi": qi, "set": questions.set[qi], "answer": text,
            "ok": norm(questions.ground_truth[qi]) in norm(text), "tokens_in": u.i, "cost_usd": u.i * PRICE_IN + u.o * PRICE_OUT}

jobs = [(v, rep, qi) for v in VARIANTS for rep in range(REPEATS) for qi in range(len(questions))]
log(len(jobs), "generation calls")
with ThreadPoolExecutor(max_workers=8) as pool:
    gen = pd.DataFrame(list(pool.map(run, jobs)))
nums = lambda t: re.findall(r"\d+(?:\.\d+)?", str(t).replace(",", ""))
gen["ground_truth"] = gen.qi.map(questions.ground_truth)
gen["ok_loose"] = [all(n in nums(a) for n in nums(g)) if nums(g) else o for a, g, o in zip(gen.answer, gen.ground_truth, gen.ok)]
gen.to_csv(OUT / "raw.csv", index=False)

# ---------------------------------------------------------------- summary and paired intervals against A
rng = np.random.default_rng(0)
def ci(diff):
    m = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])
def per_q(s, v):
    return gen[(gen.set == s) & (gen.variant == v)].groupby("qi").ok.mean().sort_index().values
def per_q_hit(s, v, col):
    return retr[(retr.set == s) & (retr.variant == v)].sort_values("qi")[col].astype(float).values

rows = []
for s in ["hand", "generated"]:
    for v in VARIANTS:
        a, a0 = per_q(s, v), per_q(s, "A base (20 candidates)")
        h, h0 = per_q_hit(s, v, "hit_context"), per_q_hit(s, "A base (20 candidates)", "hit_context")
        g = gen[(gen.set == s) & (gen.variant == v)]
        r = retr[(retr.set == s) & (retr.variant == v)]
        row = {"set": s, "n": len(a), "variant": v, "hit4": r.hit4.mean(), "hit_context": r.hit_context.mean(),
               "answer_rate": a.mean(), "answer_loose": g.groupby("repeat").ok_loose.mean().mean(),
               "context_chars": r.context_chars.mean(), "tokens_in": g.tokens_in.mean(), "cost_per_100": g.cost_usd.mean() * 100}
        if v != "A base (20 candidates)":
            lo, hi = ci(a - a0); row.update(d_answer=(a - a0).mean(), d_lo=lo, d_hi=hi)
            lo, hi = ci(h - h0); row.update(d_hit=(h - h0).mean(), dh_lo=lo, dh_hi=hi)
        rows.append(row)
summ = pd.DataFrame(rows).round(3)
summ.to_csv(OUT / "summary.csv", index=False)
cov.to_csv(OUT / "filter_coverage.csv")
pd.set_option("display.width", 250)
print(summ.to_string(index=False))
