from typing import List, Dict
import numpy as np
from rank_bm25 import BM25Okapi


# 1. Chunking
def chunk_documents(docs: List[Dict]) -> List[Dict]:
    chunks = []

    for doc in docs:
        doc_id = doc["doc_id"]

        for p in doc["paragraphs"]:
            chunk = {
                "chunk_id": f"{doc_id}_p{p['num']}",
                "doc_id": doc_id,
                "paragraph_number": p["num"],
                "text": p["text"],
            }
            chunks.append(chunk)

    return chunks


# 2. Indexing (BM25 + dense embeddings)
def build_index(chunks: List[Dict], embed_model):
    """
    Build both:
    - BM25 lexical index
    - dense embedding matrix
    Return a simple db object containing everything needed for retrieval.
    """

    texts = [c["text"] for c in chunks]

    # lexical index
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)

    # dense semantic
    dense = embed_model.encode(texts, normalize_embeddings=True)

    db = {
        "chunks": chunks,
        "bm25": bm25,
        "dense": np.asarray(dense, dtype=np.float32),
    }

    return db



# 3. Retrieval (hybrid + simple fusion)
def retrieve(query: str, db, k: int = 5):
    """
    Hybrid retrieval:
    - BM25 scores
    - dense cosine similarity
    - simple score fusion
    """

    chunks = db["chunks"]
    bm25 = db["bm25"]
    dense = db["dense"]

    # BM25
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_rank = np.argsort(-bm25_scores)[:50]

    # Dense
    q_vec = embed_model.encode([query], normalize_embeddings=True)[0]
    dense_scores = dense @ q_vec
    dense_rank = np.argsort(-dense_scores)[:50]

    # Fusion
    scores = {}

    for ranks in [bm25_rank, dense_rank]:
        for r, idx in enumerate(ranks):
            scores[idx] = scores.get(idx, 0) + 1.0 / (60 + r)

    final_idx = sorted(scores, key=scores.get, reverse=True)[:k]

    return [chunks[i] for i in final_idx]