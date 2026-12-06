# Track C Data Split & Leakage-Safe Generation Plan

## 1. Knowledge Availability vs. Question/Answer Leakage
- **Intentional (Knowledge Availability):** Training `eval_v2` on QA pairs synthesized from `examples/eval_corpus_v2/` (30 documents, 60 chunks). RAG baselines also have access to all 30 documents via chunk retrieval; excluding source documents from Engram would make Engram incapable of answering those facts.
- **Leakage (Prohibited):** Providing `examples/eval_suite_v2.json` to `ReflectionSynthesizer`, or training on generated QA pairs that duplicate evaluation questions or leak exact evaluation answers/facts in eval phrasing.

## 2. Ingestion & Splitting Audit (`src/engram/synth/pipeline.py` & `src/engram/train/dataset.py`)
- **Input isolation:** `engram ingest examples/eval_corpus_v2 --out data/eval_corpus_v2 --local` reads only `.md/.txt/.pdf/.py` documents in `examples/eval_corpus_v2/` (`load_corpus`). It never reads `examples/eval_suite_v2.json`.
- **Pre-training inspection:** `engram ingest` writes `reflection.jsonl`, `train.jsonl`, and `valid.jsonl` (each with `metadata.doc_id`, `metadata.chunk_id`, `metadata.step_source`, `metadata.entities`) and stops before `engram train`, allowing full leakage inspection prior to training.
- **Train vs. Validation separation:** `ReflectionSynthesizer.run` deduplicates by `question.lower().strip()`, shuffles deterministically with `random.Random(seed=42)`, and splits `valid_pairs = shuffled[:val_count]` / `train_pairs = shuffled[val_count:]` (`valid_ratio=0.1`). `train.jsonl` and `valid.jsonl` are disjoint QA splits; `valid.jsonl` is never used during `eval_suite_v2.json` grading or threshold tuning.
- **CLI gap noted:** `engram ingest` does not expose `--seed` on CLI (fixed at `seed=42` inside `ReflectionSynthesizer.run`), and `engram ingest` does not accept an external pre-split JSONL directly (`engram train --data <dir>` does).

## 3. Pre-Training Leakage Filtering & Verification Plan
1. Run `engram ingest` into `data/eval_corpus_v2/`.
2. Run `check_benchmark_leakage(suite.cases, train_jsonl=Path('data/eval_corpus_v2/train.jsonl'), valid_jsonl=Path('data/eval_corpus_v2/valid.jsonl'))`.
3. If any generated `train.jsonl` / `valid.jsonl` pair triggers `question_exact`, `question_near_duplicate` (token Jaccard `>= 0.85`), or `expected_answer_overlap` against `examples/eval_suite_v2.json`, remove those overlapping pairs from `train.jsonl` / `valid.jsonl` **before** running `engram train` (preserving `eval_suite_v2.json` untouched).
4. **Known limitation:** Lexical/Jaccard checks cannot catch low-overlap semantic paraphrases without an embedding/LLM judge; manually spot-check `train.jsonl` for any semantic duplicates of `eval_suite_v2.json` questions.
