"""Chunk-size sweep for the final pipeline.

For each (chunk_size, overlap) we rebuild the dense index and BM25, then compare R0 (dense), R1 (BM25) and
R5 (BM25 0.7 + dense 0.3 merge, re-rank the top 2k, keep k) on the 20 hand-written and 100 generated questions.

Context budget: k = round(4000 / chunk_size), so the model sees about 4,000 characters whatever the chunk size
(the "k=4" rows keep k fixed at 4 instead). Generation runs only for R5 at the equal budget, structured short prompt.

Outputs: analysis/chunking/{retrieval,raw,summary}.csv. Embeddings and indexes are cached under data/.
Run from the repo root:  python analysis/chunking_sweep.py   (CPU: roughly 1.5 hours for all sizes)
"""
import os
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pymupdf
import torch
from dotenv import find_dotenv, load_dotenv
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

load_dotenv(find_dotenv(), override=True)
OUT = Path("analysis/chunking"); OUT.mkdir(parents=True, exist_ok=True)
CONFIGS = [(1000, 150), (500, 75), (1500, 225), (750, 110), (2000, 300)]
if len(sys.argv) > 1:
    CONFIGS = [c for c in CONFIGS if str(c[0]) in sys.argv[1:]]
BUDGET, CAND_K, REPEATS = 4000, 20, 2
PRICE_IN, PRICE_OUT = 0.15 / 1e6, 0.60 / 1e6
norm = lambda t: re.sub(r"\s+", " ", str(t)).lower().strip()
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------------------------------------------------------------- pages and questions
PAGES = Path("data/pages.pkl")
if PAGES.exists():
    pages = pickle.load(open(PAGES, "rb"))
else:
    pages = []
    for pdf in sorted(Path("data/ipcc_reports").glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc):
                pages.append(Document(page_content=page.get_text(), metadata={"source": str(pdf), "page": i}))
    pickle.dump(pages, open(PAGES, "wb"))
log(len(pages), "pages")

questions = pd.concat([
    pd.read_csv("questions.csv")[["question", "ground_truth"]].assign(set="hand"),
    pd.read_csv("analysis/generated_questions.csv")[["question", "ground_truth"]].assign(set="generated"),
], ignore_index=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={"device": DEVICE},
                            encode_kwargs={"batch_size": 128, "normalize_embeddings": True})
ce = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", model_kwargs={"device": DEVICE})

# ---------------------------------------------------------------- generation pieces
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

def fmt(docs):  # no truncation: chunks differ in size here
    return "\n---\n".join(f"[{i}] ({Path(d.metadata['source']).name}, p.{d.metadata.get('page', 0) + 1})\n{d.page_content}"
                          for i, d in enumerate(docs, 1))

def render(out, docs):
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

def rrf(lists, weights, c=60):
    score, keep = {}, {}
    for docs, w in zip(lists, weights):
        for r, d in enumerate(docs, 1):
            score[d.page_content] = score.get(d.page_content, 0.0) + w / (r + c)
            keep.setdefault(d.page_content, d)
    return [keep[k] for k in sorted(score, key=score.get, reverse=True)]

# ---------------------------------------------------------------- per configuration
def build(size, overlap):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    docs = [d for d in splitter.split_documents(pages) if len(d.page_content.strip()) > 50]
    if size == 1000 and overlap == 150 and Path("data/faiss_index").exists():
        vs = FAISS.load_local("data/faiss_index", emb, allow_dangerous_deserialization=True)
        log(f"{size}/{overlap}: {len(docs)} chunks, loaded the existing index ({vs.index.ntotal} vectors)")
        return docs, vs
    path = Path(f"data/faiss_c{size}")
    if path.exists():
        vs = FAISS.load_local(str(path), emb, allow_dangerous_deserialization=True)
        log(f"{size}/{overlap}: {len(docs)} chunks, loaded cached index")
        return docs, vs
    log(f"{size}/{overlap}: {len(docs)} chunks, embedding (this is the slow part)")
    texts = [d.page_content for d in docs]
    vecs, t0 = [], time.time()
    for s in range(0, len(texts), 4000):
        vecs.extend(emb.embed_documents(texts[s:s + 4000]))
        log(f"  embedded {min(s + 4000, len(texts))}/{len(texts)} ({(s + 4000) / (time.time() - t0):.0f}/s)")
    vs = FAISS.from_embeddings(list(zip(texts, vecs)), emb, metadatas=[d.metadata for d in docs])
    vs.save_local(str(path))
    return docs, vs

def run_config(size, overlap):
    docs, vs = build(size, overlap)
    bm25 = BM25Retriever.from_documents(docs, k=CAND_K, preprocess_func=lambda t: re.findall(r"\w+", t.lower()))
    dense = vs.as_retriever(search_kwargs={"k": CAND_K})
    bm25.invoke(questions.question[0]); dense.invoke(questions.question[0])  # warm-up
    k_eq = max(1, round(BUDGET / size))
    ks = {"equal budget": k_eq} if k_eq == 4 else {"equal budget": k_eq, "k=4": 4}

    cands = []
    for q in questions.question:
        t = time.perf_counter(); b = bm25.invoke(q); tb = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); d = dense.invoke(q); td = (time.perf_counter() - t) * 1000
        cands.append((b, d, tb, td))
    log(f"{size}/{overlap}: candidates fetched")

    rrows, final_docs = [], {}
    for mode, k in ks.items():
        for qi, (b, d, tb, td) in enumerate(cands):
            q = questions.question[qi]
            t = time.perf_counter()
            merged = rrf([b, d], [0.7, 0.3])[:2 * k]
            sc = ce.score([(q, x.page_content) for x in merged])
            r5 = [x for _, x in sorted(zip(sc, merged), key=lambda z: -z[0])][:k]
            ms5 = tb + td + (time.perf_counter() - t) * 1000
            for name, dd, ms in [("R0 dense", d[:k], td), ("R1 BM25", b[:k], tb), ("R5 lighter hybrid", r5, ms5)]:
                gt = norm(questions.ground_truth[qi])
                rank = next((i for i, x in enumerate(dd, 1) if gt in norm(x.page_content)), None)
                rrows.append({"chunk": size, "overlap": overlap, "mode": mode, "k": k, "retriever": name, "qi": qi,
                              "set": questions.set[qi], "hit": gt in norm(" ".join(x.page_content for x in dd)),
                              "rr": 1 / rank if rank else 0.0, "retrieval_ms": ms,
                              "context_chars": sum(len(x.page_content) for x in dd)})
                if name.startswith("R5") and mode == "equal budget":
                    final_docs[qi] = dd
    retr = pd.DataFrame(rrows)
    retr.to_csv(OUT / f"retrieval_{size}.csv", index=False)
    log(f"{size}/{overlap}: retrieval done")
    print(retr.groupby(["mode", "retriever", "set"]).hit.mean().unstack().round(3).to_string(), flush=True)

    # generation: R5, equal budget, structured short prompt
    def run(job):
        rep, qi = job
        u = Usage(); t = time.perf_counter()
        out = chain.invoke({"context": fmt(final_docs[qi]), "question": questions.question[qi]}, config={"callbacks": [u]})
        ms = (time.perf_counter() - t) * 1000
        text = render(out, final_docs[qi])
        return {"chunk": size, "repeat": rep, "qi": qi, "set": questions.set[qi], "answer": text,
                "ok": norm(questions.ground_truth[qi]) in norm(text), "gen_ms": ms, "tokens_in": u.i,
                "cost_usd": u.i * PRICE_IN + u.o * PRICE_OUT}
    jobs = [(rep, qi) for rep in range(REPEATS) for qi in range(len(questions))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        gen = pd.DataFrame(list(pool.map(run, jobs)))
    nums = lambda t: re.findall(r"\d+(?:\.\d+)?", str(t).replace(",", ""))
    gen["ground_truth"] = gen.qi.map(questions.ground_truth)
    gen["ok_loose"] = [all(n in nums(a) for n in nums(g)) if nums(g) else o for a, g, o in zip(gen.answer, gen.ground_truth, gen.ok)]
    gen.to_csv(OUT / f"raw_{size}.csv", index=False)
    log(f"{size}/{overlap}: generation done")
    del bm25, dense, vs, docs

for size, overlap in CONFIGS:
    run_config(size, overlap)
    summarise = True

# ---------------------------------------------------------------- summary over whatever is finished
def summarise():
    rr = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("retrieval_*.csv"))])
    gg = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("raw_*.csv"))])
    rows = []
    for (size, mode, ret, s), d in rr.groupby(["chunk", "mode", "retriever", "set"]):
        row = {"chunk": size, "mode": mode, "k": int(d.k.iloc[0]), "retriever": ret, "set": s, "n": len(d),
               "hit_rate": d.hit.mean(), "mrr": d.rr.mean(), "retrieval_ms": d.retrieval_ms.mean(), "context_chars": d.context_chars.mean()}
        if ret.startswith("R5") and mode == "equal budget":
            g = gg[(gg.chunk == size) & (gg.set == s)]
            row.update(answer_rate=g.groupby("repeat").ok.mean().mean(), answer_loose=g.groupby("repeat").ok_loose.mean().mean(),
                       tokens_in=g.tokens_in.mean(), cost_per_100=g.cost_usd.mean() * 100, gen_ms=g.gen_ms.mean())
        rows.append(row)
    summ = pd.DataFrame(rows).round(3)
    summ.to_csv(OUT / "summary.csv", index=False)
    return summ

pd.set_option("display.width", 250)
summ = summarise()
print(summ.to_string(index=False))
