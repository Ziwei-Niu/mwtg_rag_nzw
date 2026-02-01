
## 0) Setup
```
pip install -r requirements.txt
```

## 1) Ingest 
```bash
python ingest.py --booklets_dir ./dataset --out_dir data
```

## 2) Build index
BM25-only (fastest):
```bash
python index.py --chunks data/chunks.jsonl --out_dir data/index
```

BM25 + dense (using all-MiniLM-L6-v2, slower but better recall):
```bash
python index.py --chunks data/chunks.jsonl --out_dir data/index --build_dense
```

## 3) Quick sanity test with trace
```bash
python rag.py --index_dir data/index --question "What is the definition of unusual event"
```

## 4) generate submission
BM25-only:
```bash
python make_submission.py --test dataset/Test.csv --sample dataset/SampleSubmission.csv --out submission.csv
```

BM25 + dense
```bash
python make_submission.py --test dataset/Test.csv --sample dataset/SampleSubmission.csv --out submission.csv
```

## 5）Retrieval evaluation
```bash
python eval_retrieval.py --train ./dataset/Train.csv --index_dir data/index --k 10
```
