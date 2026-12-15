"""Generate evaluation questions with a verbatim answer phrase.

One question per sampled chunk. The LLM writes a question and copies the answer
phrase word for word from the chunk. We keep a question only if the phrase really
is in the chunk (after whitespace and case normalisation), is not generic, and the
question does not refer to "the passage".

Output: analysis/generated_questions.csv  (question, ground_truth, source, page, n_chunks_with_phrase)
Run from the repo root:  python analysis/generate_questions.py
"""
import os
import pickle
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pymupdf
from dotenv import find_dotenv, load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

load_dotenv(find_dotenv(), override=True)
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY missing"

N_SOURCES = 400          # candidate chunks, one per randomly chosen source file
TARGET = 100             # questions to keep
SEED = 42
CACHE = Path("data/chunks.pkl")
OUT = Path("analysis/generated_questions.csv")

norm = lambda t: re.sub(r"\s+", " ", str(t)).lower().strip()

# ---------- chunks (same settings as the main notebook)
if CACHE.exists():
    documents = pickle.load(open(CACHE, "rb"))
else:
    pages = []
    for pdf in sorted(Path("data/ipcc_reports").glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            for i, page in enumerate(doc):
                pages.append(Document(page_content=page.get_text(), metadata={"source": str(pdf), "page": i}))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    documents = [d for d in splitter.split_documents(pages) if len(d.page_content.strip()) > 50]
    pickle.dump(documents, open(CACHE, "wb"))
print(len(documents), "chunks", flush=True)

# ---------- candidate chunks: factual-looking, one per source, stratified over the 127 files
def usable(d):
    t = d.page_content
    quantities = re.findall(r"\d[\d.,]*\s?(?:%|°C|°|Gt|GtCO|ppm|ppb|mm|cm|km|W m|million|billion|trillion|ZJ|m yr|mm yr|years|per cent)", t)
    return (len(t) >= 600
            and len(quantities) >= 2                                   # states real quantities
            and len(re.findall(r"et\s+al", t)) <= 1                     # skip citation-heavy text
            and not re.search(r"doi:|\bpp\. ?\d|\(eds?\.\)|\bVol\. \d", t)  # skip reference lists
            and len(re.findall(r"\(\d{4}[a-z]?\)", t)) <= 2
            and len(re.findall(r"\n\s*\d+\s*\n", t)) <= 4)              # skip line-numbered drafts

by_src = defaultdict(list)
for d in documents:
    if usable(d):
        by_src[d.metadata["source"]].append(d)
rng = random.Random(SEED)
srcs = sorted(by_src)
rng.shuffle(srcs)
cands = []
while len(cands) < N_SOURCES:
    for s in srcs:
        if len(cands) >= N_SOURCES:
            break
        cands.append(rng.choice(by_src[s]))
print(len(cands), "candidate chunks from", len(set(d.metadata["source"] for d in cands)), "files", flush=True)

# ---------- generate
class QA(BaseModel):
    question: str = Field(description="One question, understandable with no passage at hand. Name the quantity, the period, the scenario or the report where relevant. Paraphrase; do not copy the passage's sentence.")
    answer_span: str = Field(description="The answer, copied character for character from the passage: a number with its unit or range, at most 8 words (e.g. '3.2 mm yr-1', 'by 2.5-4°C'). It must contain a digit and appear in the passage exactly.")
    reason_if_unusable: str = Field(description="Empty string if the passage states a clear numeric fact; otherwise a short reason (reference list, table, no number answer).")

class Check(BaseModel):
    answers: bool = Field(description="True only if the passage states that the answer_span is the answer to the question, with the same scenario, period and quantity as asked.")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, max_retries=5).with_structured_output(QA)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You write exam questions about IPCC climate reports. Each question has one factual answer stated in the given passage."),
    ("human", "Report file: {source}\n\nPassage:\n{passage}\n\n"
              "Write one question whose answer is stated in the passage. Rules: the question must make sense without the passage "
              "(never say 'the passage', 'the text' or 'the excerpt'); include the period, scenario or report that makes the answer unique; "
              "the answer_span must be a short numeric phrase copied exactly, character for character, from the passage. If there is no clear numeric fact, explain in reason_if_unusable."),
])
chain = prompt | llm
check_chain = ChatPromptTemplate.from_messages([
    ("human", "Passage:\n{passage}\n\nQuestion: {question}\nProposed answer: {span}\n\nDoes the passage state that the proposed answer is the answer to this question, "
              "for exactly the scenario, period and quantity the question asks about?")]) | ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=5).with_structured_output(Check)

def gen(d):
    try:
        return d, chain.invoke({"source": Path(d.metadata["source"]).name, "passage": d.page_content})
    except Exception as e:
        return d, repr(e)[:300]

with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(gen, cands))

# ---------- validate
all_norm = [norm(d.page_content) for d in documents]
BAD_Q = re.compile(r"\b(passage|the text|excerpt|context above|this section|this report|following)\b", re.I)
rows, rejected, errs = [], defaultdict(int), []
for d, qa in results:
    if isinstance(qa, str):
        rejected["API error"] += 1; errs.append(qa); continue
    if qa.reason_if_unusable.strip():
        rejected["model said not usable"] += 1; continue
    span, q = qa.answer_span.strip(), qa.question.strip()
    ns = norm(span)
    if len(ns) < 3 or len(ns.split()) > 10 or not any(c.isdigit() for c in ns):
        rejected["span length or no number"] += 1; continue
    if ns not in norm(d.page_content):
        rejected["span not verbatim in chunk"] += 1; continue
    if BAD_Q.search(q) or not q.endswith("?"):
        rejected["question wording"] += 1; continue
    try:
        if not check_chain.invoke({"passage": d.page_content, "question": q, "span": span}).answers:
            rejected["second check: passage does not support it"] += 1; continue
    except Exception:
        rejected["check error"] += 1; continue
    n_with = sum(ns in t for t in all_norm)
    if n_with > 12:
        rejected["span too generic (in >12 chunks)"] += 1; continue
    if len(ns) < 6 and n_with > 3:
        rejected["short span, too many matches"] += 1; continue
    if ns in norm(q):
        rejected["answer given in question"] += 1; continue
    rows.append({"question": q, "ground_truth": span, "source": Path(d.metadata["source"]).name,
                 "page": d.metadata["page"] + 1, "n_chunks_with_phrase": n_with})

df = pd.DataFrame(rows).drop_duplicates("question").drop_duplicates("ground_truth")
print("first error:", errs[:1]); print("kept", len(df), "| rejected:", dict(rejected), flush=True)
df = df.sample(n=min(TARGET, len(df)), random_state=SEED).reset_index(drop=True)
df.to_csv(OUT, index=False)
print("saved", OUT, len(df), "questions; phrase found in a median of", df.n_chunks_with_phrase.median(), "chunks")
print(df.source.str.extract(r"^(IPCC_AR6|WG1AR5|WGIIAR5|ipcc_wg3_ar5|SR15)")[0].value_counts().to_string())
