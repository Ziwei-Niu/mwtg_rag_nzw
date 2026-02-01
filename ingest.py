#!/usr/bin/env python3
"""
ingest.py
Read TG Booklet Excel files and build a paragraph-level corpus aligned with the dataset's "Paragraph(s) Number".

Outputs:
- data/chunks.jsonl  (one chunk per paragraph row)
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path

import pandas as pd

PLACEHOLDER_CHARS = {"\ufeff", "\ufffd"}  # common odd chars

def clean_text(s: str) -> str:
    s = "" if s is None else str(s)
    # Drop invisible object replacement char often used for embedded images in exports
    s = s.replace("￼", " ")
    for ch in PLACEHOLDER_CHARS:
        s = s.replace(ch, " ")
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def ingest_booklet(xlsx_path: Path) -> list[dict]:
    df = pd.read_excel(xlsx_path, sheet_name=0)
    # Expect 2 columns: paragraph number and paragraph text
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError(f"Unexpected sheet format in {xlsx_path.name}: columns={cols}")

    col_para = cols[0]
    col_text = cols[1]

    doc_id = xlsx_path.stem.replace(".xlsx", "")  # e.g., "TG Booklet 1"
    chunks = []
    for _, row in df.iterrows():
        para_raw = row.get(col_para, None)
        text_raw = row.get(col_text, None)

        # Paragraph number must be int-like
        try:
            para = int(para_raw)
        except Exception:
            continue

        text = clean_text(text_raw)
        if not text:
            continue

        # Drop pure boilerplate lines (very short or only punctuation)
        if len(text) < 8:
            continue

        chunks.append({
            "chunk_id": f"{doc_id}__p{para}",
            "doc_id": doc_id,
            "paragraph_number": para,
            "text": text,
        })
    return chunks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--booklets_dir", type=str, required=True, help="Folder containing TG Booklet *.xlsx")
    ap.add_argument("--out_dir", type=str, default="data", help="Output directory")
    args = ap.parse_args()

    booklets_dir = Path(args.booklets_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    for xlsx in sorted(booklets_dir.glob("TG Booklet *.xlsx")):
        all_chunks.extend(ingest_booklet(xlsx))

    out_path = out_dir / "chunks.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_chunks)} chunks to {out_path}")

if __name__ == "__main__":
    main()
