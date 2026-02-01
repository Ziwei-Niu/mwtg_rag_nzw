from __future__ import annotations
import argparse, json, pickle, re, time, os
from pathlib import Path
import numpy as np

from rank_bm25 import BM25Okapi


def simple_tokenize(text: str) -> list[str]:
    # lowercase + keep alphanumerics
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return [t for t in text.split() if t]


def load_chunks(chunks_path: Path) -> list[dict]:
    chunks = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def build_bm25(chunks: list[dict]) -> tuple[BM25Okapi, list[list[str]]]:
    corpus_tokens = [simple_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(corpus_tokens)
    return bm25, corpus_tokens


def download_model_with_progress(model_name: str) -> str:
    """
    Download HF repo with progress (first run). Returns local path.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(f"\n[Dense] Model = {model_name}", flush=True)
    print("[Dense] Checking / downloading from HuggingFace (progress bar appears if needed)...", flush=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required. Install it with:\n"
            "  pip install -U huggingface_hub"
        ) from e

    cache_dir = os.path.expanduser("~/.cache/huggingface")

    local_path = snapshot_download(
        repo_id=model_name,
        cache_dir=cache_dir,
        resume_download=True,
        local_files_only=False,
    )
    return local_path


def maybe_build_dense(chunks: list[dict], model_name: str, batch_size: int = 16):
    """
    Dense embeddings are optional. On Apple Silicon, CPU is fine for this dataset size.
    Adds visible download progress + timing.
    """
    t0 = time.time()
    local_path = download_model_with_progress(model_name)
    print(f"[Dense] Download/cache ready. elapsed={time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    print("[Dense] Initializing SentenceTransformer (CPU)...", flush=True)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(local_path, device="cpu")
    print(f"[Dense] Model initialized. elapsed={time.time()-t1:.1f}s", flush=True)

    texts = [c["text"] for c in chunks]
    print(f"[Dense] Encoding {len(texts)} chunks (batch_size={batch_size}) ...", flush=True)

    t2 = time.time()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    print(f"[Dense] Encoding done. elapsed={time.time()-t2:.1f}s", flush=True)

    return np.asarray(emb, dtype=np.float32), model_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=str, default="data/chunks.jsonl")
    ap.add_argument("--out_dir", type=str, default="data/index")
    ap.add_argument("--build_dense", action="store_true")
    ap.add_argument("--dense_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--dense_batch_size", type=int, default=16, help="Lower is safer on Apple Silicon")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[BM25] Loading chunks...", flush=True)
    chunks = load_chunks(Path(args.chunks))
    print(f"[BM25] Loaded {len(chunks)} chunks.", flush=True)

    print("[BM25] Building BM25...", flush=True)
    bm25, _ = build_bm25(chunks)

    with (out_dir / "chunks.pkl").open("wb") as f:
        pickle.dump(chunks, f)
    with (out_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)

    print(f"[BM25] Built for {len(chunks)} chunks.", flush=True)

    if args.build_dense:
        emb, model_name = maybe_build_dense(chunks, args.dense_model, batch_size=args.dense_batch_size)
        np.save(out_dir / "dense.npy", emb)
        (out_dir / "dense_model.txt").write_text(model_name, encoding="utf-8")
        print(f"[Dense] Embeddings saved: {emb.shape} using {model_name}", flush=True)


if __name__ == "__main__":
    main()