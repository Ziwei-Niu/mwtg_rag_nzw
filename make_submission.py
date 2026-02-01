from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import rag


def load_dense_model(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="Test.csv (ID, Question Text)")
    ap.add_argument("--sample", required=True, help="SampleSubmission.csv (ID, Target)")
    ap.add_argument("--index_dir", default="data/index")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--k", type=int, default=5)

    ap.add_argument("--use_dense", action="store_true", help="Use dense if index contains dense.npy + dense_model.txt")
    ap.add_argument("--dense_device", default="cpu")
    ap.add_argument("--fallback_bm25", action="store_true", help="Fallback to BM25-only if dense fails to load")

    ap.add_argument("--use_ollama", action="store_true")
    ap.add_argument("--ollama_model", default="llama3.2:3b")

    args = ap.parse_args()

    index_dir = Path(args.index_dir)

    print("Loading index")
    chunks, bm25, dense, dense_model_name = rag.load_index(index_dir)

    has_dense_index = (dense is not None) and bool(dense_model_name)
    use_dense = args.use_dense and has_dense_index

    st_model = None
    if use_dense:
        print("Loading dense model")
        try:
            st_model = load_dense_model(dense_model_name, device=args.dense_device)
        except Exception as e:
            if args.fallback_bm25:
                use_dense = False
                dense = None
                dense_model_name = ""
                st_model = None
                print("Dense model load failed, fallback to BM25-only")
                print(f"Reason: {e.__class__.__name__}: {e}")
            else:
                raise
    else:
        dense = None
        dense_model_name = ""

    print("Loading test questions")
    test = pd.read_csv(args.test)
    if "ID" not in test.columns or "Question Text" not in test.columns:
        raise ValueError(f"Test.csv must contain ID and Question Text. Found: {list(test.columns)}")

    id2question = {str(r["ID"]): str(r["Question Text"]) for _, r in test.iterrows()}

    print("Loading submission template")
    sample = pd.read_csv(args.sample)
    if "ID" not in sample.columns:
        raise ValueError(f"SampleSubmission.csv must contain ID. Found: {list(sample.columns)}")

    template_ids = sample["ID"].astype(str).tolist()

    pred_cache: dict[str, dict[str, str]] = {}

    def predict_for_qid(qid: str) -> dict[str, str]:
        qtext = id2question.get(qid, "")
        if not qtext:
            return {
                "keywords": "",
                "paragraph(s)_number": "",
                "question_answer": "cannot find in sources",
                "reference_document": "",
            }

        top = rag.retrieve(
            qtext,
            chunks,
            bm25,
            dense=dense if use_dense else None,
            dense_model_name=dense_model_name if use_dense else "",
            k=args.k,
            trace=False,
            _cached_st_model=st_model if use_dense else None,
        )

        if rag.should_abstain(qtext, top, has_dense=use_dense):
            return {
                "keywords": rag.make_keywords(qtext, top) if top else "",
                "paragraph(s)_number": "",
                "question_answer": "cannot find in sources",
                "reference_document": "",
            }

        if args.use_ollama:
            ans = rag.ollama_answer(qtext, top, model=args.ollama_model).strip()
            if ans.lower() == "cannot find in sources":
                return {
                    "keywords": rag.make_keywords(qtext, top),
                    "paragraph(s)_number": "",
                    "question_answer": "cannot find in sources",
                    "reference_document": "",
                }
            return {
                "keywords": rag.make_keywords(qtext, top),
                "paragraph(s)_number": rag.format_paragraphs(top, max_n=3),
                "question_answer": ans,
                "reference_document": top[0]["doc_id"],
            }

        return {
            "keywords": rag.make_keywords(qtext, top),
            "paragraph(s)_number": rag.format_paragraphs(top, max_n=3),
            "question_answer": rag.extractive_answer(top),
            "reference_document": top[0]["doc_id"],
        }

    print("Generating submission")
    targets: list[str] = []

    for rid in tqdm(template_ids, total=len(template_ids)):
        base, field = rid.split("_", 1)
        qid = base

        if qid not in pred_cache:
            pred_cache[qid] = predict_for_qid(qid)

        pred = pred_cache[qid]

        if field == "keywords":
            targets.append(pred["keywords"])
        elif field == "paragraph(s)_number":
            targets.append(pred["paragraph(s)_number"])
        elif field == "question_answer":
            targets.append(pred["question_answer"])
        elif field == "reference_document":
            targets.append(pred["reference_document"])
        else:
            raise ValueError(f"Unknown field in template ID: {field}")

    out_df = sample.copy()
    out_df["Target"] = targets
    out_df.to_csv(args.out, index=False)

    qa = out_df[out_df["ID"].str.endswith("_question_answer")]["Target"].astype(str)
    abstain_count = int((qa.str.lower() == "cannot find in sources").sum())

    mode = "bm25+dense" if use_dense else "bm25"
    print(f"Saved: {args.out}")
    print(f"Mode: {mode}")
    print(f"Questions processed: {len(pred_cache)}")
    print(f"Abstain count: {abstain_count}/{len(qa)}")


if __name__ == "__main__":
    main()