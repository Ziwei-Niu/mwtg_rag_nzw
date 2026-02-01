from __future__ import annotations
import argparse, pandas as pd
from pathlib import Path
from rag import retrieve, load_index
import numpy as np

def parse_paras(s: str) -> set[int]:
    s = "" if pd.isna(s) else str(s)
    out = set()
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a,b = part.split("-",1)
            try:
                a=int(a); b=int(b)
                for x in range(min(a,b), max(a,b)+1):
                    out.add(x)
            except:
                pass
        else:
            try:
                out.add(int(part))
            except:
                pass
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, required=True)
    ap.add_argument("--index_dir", type=str, default="data/index")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.train)
    chunks, bm25, dense, dense_model_name = load_index(Path(args.index_dir))

    hit = 0
    total = 0

    for _, r in df.iterrows():
        q = r["Question Text"]
        gold_doc = str(r["Reference Document"]).strip()
        gold_paras = parse_paras(r["Paragraph(s) Number"])
        top = retrieve(q, chunks, bm25, dense=dense, dense_model_name=dense_model_name, k=args.k, trace=False)

        ok = False
        for c in top:
            if c["doc_id"] == gold_doc and int(c["paragraph_number"]) in gold_paras:
                ok = True
                break
        hit += 1 if ok else 0
        total += 1

    print(f"Recall@{args.k}: {hit/total:.4f} ({hit}/{total})")

if __name__ == "__main__":
    main()
