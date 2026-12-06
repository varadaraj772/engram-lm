# Track C Experiment Protocol: Native Engram vs. RAG Baselines

## 1. Objective
Evaluate native Engram (`EM` + `MEM` 3-stage parametric interrogation) against the Track B RAG baselines (`BM25`, `VectorRAG`, `HybridRAG` + `Qwen/Qwen2.5-3B-Instruct` MLX reader) on `examples/eval_suite_v2.json` (`examples/eval_corpus_v2/`, 30 documents / 60 chunks, 30 questions across 6 categories) using identical questions, expected answers, `safe_answer_grader`, and `MethodMetrics` definitions.

## 2. Why `artifacts/adapters/engram-self` Cannot Be Used for Track C
- `artifacts/adapters/engram-self` (`Qwen/Qwen2.5-1.5B-Instruct`, MLX LoRA `rank=16`, `iters=700`, `552` train / `61` valid samples) was trained on `data/self_corpus/` (`src/engram/` Python source code), **not** on `examples/eval_corpus_v2/`.
- Running `engram-self` on `eval_suite_v2.json` would only measure out-of-domain abstention, not parametric recall on the Borealis DB corpus.

## 3. Prerequisite Adapter-Training Plan (Separate Sequential Stages)
1. **Stage 1 - Synthesize QA pairs from `examples/eval_corpus_v2/` (EM 3B local MLX, ~6.5 GB peak):**
   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/engram ingest examples/eval_corpus_v2 --out data/eval_corpus_v2 --local
   ```
2. **Stage 2 - Leakage check before training (CPU-only, < 100 MB):**
   Verify `check_benchmark_leakage` on `examples/eval_suite_v2.json` against `data/eval_corpus_v2/train.jsonl` and `data/eval_corpus_v2/valid.jsonl`. Flag any overlapping questions/answers prior to evaluation.
3. **Stage 3 - Train dedicated `eval_v2` MLX LoRA cartridge (MEM 1.5B only, ~4.1 GB peak):**
   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/engram train \
     --data data/eval_corpus_v2 \
     --backend mlx \
     --base-model Qwen/Qwen2.5-1.5B-Instruct \
     --name eval_v2
   ```

## 4. Track C Execution Protocol & Architecture Separation
- **RAG Baselines (`BM25`, `VectorRAG`, `HybridRAG`):** Single-pass `Qwen/Qwen2.5-3B-Instruct` MLX reader (`temperature=0.0`, `max_tokens=256`, `timeout_s=45.0`, `top_k=3` retrieved chunks).
- **Native Engram (`Engram (MeMo)`):** Frozen `EM` (`Qwen/Qwen2.5-3B-Instruct`, MLX) interrogating fine-tuned `MEM` (`Qwen/Qwen2.5-1.5B-Instruct` + `artifacts/adapters/eval_v2`, MLX) over the 3-stage detective loop (`depth="standard"`).
- **Important Architectural Distinction:** RAG baselines read retrieved verbatim chunks at inference time; Engram has zero runtime corpus access and executes multi-turn `EM` <-> `MEM` probing (`~4-12` model calls/query vs. `1` call/query for RAG).

## 5. Proposed Eventual Track C Command (Do Not Execute Until `eval_v2` Adapter Exists)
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

## 6. Metrics Reported
- Overall `accuracy`, `valid_accuracy`, 95% Wilson CI, `error_count`, `valid_count`, `all_failed`.
- `correct_answer`, `incorrect_answer`, `correct_abstention`, `incorrect_abstention`, `model_error` counts in `case_records`.
- `abstention_precision`, `abstention_recall`, `hallucination_rate`.
- `mean_latency_ms`, `p95_latency_ms`.
- `token_usage_available` (explicitly `False` for local MLX `LocalChatClient` / `LocalMemoryClient`, never invented).
- Per-category `category_accuracy` and `category_error_counts`.

## 7. Blockers & Unresolved Methodological Issues
1. **No `eval_v2` adapter exists yet** (current `engram-self` is trained on `src/engram/`).
2. **Pre-training leakage scrubbing:** After `engram ingest`, any generated QA pairs matching `eval_suite_v2.json` via `check_benchmark_leakage` must be filtered out before `engram train`.
3. **Token accounting on local MLX:** `LocalChatClient` and `LocalMemoryClient` do not return `prompt_tokens` / `completion_tokens`, so token-cost comparison against RAG is unavailable locally.
4. **Latency asymmetry:** Single-turn RAG (`~0.85s/query`) vs. multi-turn 3-stage Engram (`~18.8s/query`) reflects architectural call count (`1` vs. `4-12` calls).
