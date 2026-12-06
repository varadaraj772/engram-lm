# Track C Evaluation Command Audit

## 1. Audited Command
```bash
HF_HUB_OFFLINE=1 .venv/bin/engram eval \
  --corpus examples/eval_corpus_v2 \
  --suite examples/eval_suite_v2.json \
  --adapter artifacts/adapters/eval_v2 \
  --train-data data/eval_corpus_v2/train.jsonl \
  --rag-reader mlx \
  --rag-model Qwen/Qwen2.5-3B-Instruct \
  --grade-mode safe \
  --local \
  --report-out artifacts/eval_v2_track_c.json
```

## 2. Exact Model Roles Verified in `src/engram/cli.py`
- **Engram `MEM`:** `LocalMemoryClient(adapter_dir=Path("artifacts/adapters/eval_v2"))` -> loads `Qwen/Qwen2.5-1.5B-Instruct` + `eval_v2` MLX LoRA adapter (`manifest.json`).
- **Engram `EM`:** `LocalChatClient(model="Qwen/Qwen2.5-3B-Instruct")` (triggered by `--local`, resolved via `_resolve_local_model(settings.em_model)`).
- **RAG Reader (`BM25`, `VectorRAG`, `HybridRAG`):** `LocalChatClient(model="Qwen/Qwen2.5-3B-Instruct", backend="mlx", max_tokens=256)` wrapped in `make_openai_rag_runner(..., temperature=0.0, max_tokens=256, timeout_s=45.0)`.
- **No competing/duplicate 3B model load:** `LocalChatClient` shares the process-wide `_MODEL_CACHE["Qwen/Qwen2.5-3B-Instruct"]` in `src/engram/local_llm.py`, so `Qwen/Qwen2.5-3B-Instruct` is loaded **once** and shared between `Engram EM` and the RAG reader.

## 3. Single-Report Grading & Fairness Verification
- Passing `--grade-mode safe` (added to `engram eval` in `src/engram/cli.py`) ensures `BM25`, `VectorRAG`, `HybridRAG`, and `Engram (MeMo)` are all evaluated in one `BenchmarkReport` using `safe_answer_grader`, identical `eval_suite_v2.json` questions, identical expected answers, and identical abstention/hallucination definitions.
- `run_comparative_benchmark` records `rag_reader_backend="mlx"`, `rag_reader_model="Qwen/Qwen2.5-3B-Instruct"`, `rag_temperature=0.0`, `rag_max_tokens=256`, `rag_timeout_s=45.0`, `engram_adapter="artifacts/adapters/eval_v2"`, and `architectural_notes` documenting the `EM+MEM` vs. single-pass RAG architectural differences.
