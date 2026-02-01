from __future__ import annotations

import argparse
import json
import pickle
import re
import subprocess
from pathlib import Path

import numpy as np


# stopword to reduce noisy keyword overlap
STOPWORDS = {
    "a","an","the","and","or","but","if","then","else","when","where","why","how","what","which","who",
    "is","are","was","were","be","been","being","do","does","did",
    "to","of","in","on","at","for","from","by","with","about","as","into",
    "this","that","these","those","it","its","they","them","their",
    "can","could","should","would","may","might","must","will",
    "more","most","some","any","each","few","many","much"
}


def tokenize(text: str) -> list[str]:
    """basic tokenizer for BM25 and keyword matching"""
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def content_tokens(text: str) -> list[str]:
    """remove stopwords + very short tokens"""
    return [t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS]


def fuse_ranks(rank_lists, k=60):
    """simple RRF rank fusion"""
    scores = {}
    for ranks in rank_lists:
        for pos, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return scores


def load_index(index_dir: Path):
    """load prebuilt chunks + bm25 + optional dense"""
    with open(index_dir / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    with open(index_dir / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)

    dense = None
    dense_model = None

    if (index_dir / "dense.npy").exists():
        dense = np.load(index_dir / "dense.npy")
        dense_model = (index_dir / "dense_model.txt").read_text().strip()

    return chunks, bm25, dense, dense_model


def load_sentence_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def retrieve(query, chunks, bm25, dense=None, dense_model_name=None, k=5, trace=False, _cached_st_model=None):
    """hybrid retrieval: BM25 + optional dense + rank fusion"""

    # BM25 lexical retrieval
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_rank = list(np.argsort(-np.asarray(bm25_scores))[:max(80, k)])

    rank_lists = [bm25_rank]
    dense_scores = None

    # semantic retrieval with dense
    if dense is not None and dense_model_name:
        model = _cached_st_model or load_sentence_model(dense_model_name)

        qv = model.encode([query], normalize_embeddings=True)[0]
        dense_scores = dense @ qv

        dense_rank = list(np.argsort(-dense_scores)[:max(80, k)])
        rank_lists.append(dense_rank)

    # fuse rankings
    fused = fuse_ranks(rank_lists)
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)

    top = []
    for idx, score in ranked[:k]:
        item = dict(chunks[idx])
        item["score"] = float(score)

        if dense_scores is not None:
            item["dense_cos"] = float(dense_scores[idx])

        top.append(item)

    if trace:
        print("Top chunks:")
        for i, t in enumerate(top, 1):
            print(i, t["chunk_id"], t["score"])

    return top


def should_abstain(query, top_chunks, has_dense):
    """
    basic safety gate:
    - low token overlap
    - weak score
    - low dense similarity
    """

    if not top_chunks:
        return True

    qset = set(content_tokens(query))

    overlap = 0
    for c in top_chunks[:3]:
        overlap = max(overlap, len(qset & set(content_tokens(c["text"]))))

    if overlap < 2:
        return True

    if top_chunks[0]["score"] < (0.018 if has_dense else 0.012):
        return True

    if has_dense and top_chunks[0].get("dense_cos", 0) < 0.25:
        return True

    return False


def extractive_answer(top_chunks):
    """simple extractive baseline"""
    text = " ".join(c["text"] for c in top_chunks[:2])
    return text[:900]


def ollama_answer(query, top_chunks, model="llama3.2:3b"):
    """LLM answer using only retrieved evidence"""

    evidence = "\n".join(c["text"] for c in top_chunks[:3])

    prompt = f"""
    Answer only using the evidence.
    If not found, output exactly: cannot find in sources

    Question: {query}

    Evidence:
    {evidence}
    """.strip()

    r = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode(),
        stdout=subprocess.PIPE
    )

    out = r.stdout.decode().strip()
    return out if out else "cannot find in sources"

def make_keywords(query, top_chunks):
    toks = list(dict.fromkeys(content_tokens(query)))
    return ", ".join(toks[:8])

def format_paragraphs(top_chunks, max_n=3):
    paras = sorted({int(c["paragraph_number"]) for c in top_chunks[:max_n]})
    return ", ".join(map(str, paras))

def answer_question(query, index_dir: Path, use_ollama=False):
    """helper for single question debugging"""
    chunks, bm25, dense, dense_model = load_index(index_dir)

    top = retrieve(query, chunks, bm25, dense, dense_model)

    if should_abstain(query, top, dense is not None):
        return {"answer": "cannot find in sources"}

    ans = ollama_answer(query, top) if use_ollama else extractive_answer(top)

    return {
        "answer": ans,
        "doc": top[0]["doc_id"],
        "paras": format_paragraphs(top),
    }




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--use_ollama", action="store_true")

    args = ap.parse_args()

    out = answer_question(args.question, Path(args.index_dir), args.use_ollama)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()