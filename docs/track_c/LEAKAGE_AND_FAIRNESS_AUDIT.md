# Track C Leakage & Fairness Audit Report

## 1. Existing Adapter Provenance (`artifacts/adapters/engram-self`)
- **Manifest:** `name="engram-self"`, `backend="mlx"`, `base_model="Qwen/Qwen2.5-1.5B-Instruct"`, `train_samples=552`, `valid_samples=61`, `lora_rank=16`, `lora_alpha=32`, `learning_rate=0.0001`, `iters=700`.
- **Architecture (`adapter_config.json`):** `fine_tune_type="lora"`, `num_layers=24`, all 7 attention/MLP linear projections (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`).
- **Base-model revision:** Not recorded in `manifest.json` (`schema_version=1`).
- **Training corpus (`data/self_corpus/`):** `train.jsonl` (`212,942` bytes) and `valid.jsonl` (`23,270` bytes) synthesized from `src/engram/` (25 Python source files).

## 2. Leakage Check Against `examples/eval_suite_v2.json`
Executed `check_benchmark_leakage` against existing training/validation splits:
- `data/self_corpus/train.jsonl` + `data/self_corpus/valid.jsonl`: **`has_leakage = False`**, `leaked_case_ids = []`.
- `data/demo/train.jsonl` + `data/demo/valid.jsonl`: **`has_leakage = False`**, `leaked_case_ids = []`.
- **Source repository overlap:** `examples/eval_corpus_v2/` (Vanguard Cloud / Borealis DB v4) is synthetically authored and completely disjoint from `src/engram/` and `examples/sample_corpus/`.

## 3. Fairness & Methodological Limitations
1. **Adapter Domain Mismatch:** `engram-self` has zero knowledge of Borealis DB v4 (`examples/eval_corpus_v2/`). Evaluating it on `eval_suite_v2.json` tests out-of-domain abstention only, not parametric recall.
2. **Ingest-Time vs. Inference-Time Context:** Once an `eval_v2` adapter is trained via `engram ingest`, `ReflectionSynthesizer` may generate synthetic QA pairs closely resembling held-out questions. `check_benchmark_leakage` (normalized exact + token-Jaccard `>= 0.85` + non-trivial answer overlap) must be run on `data/eval_corpus_v2/train.jsonl` and `valid.jsonl` before Track C, and low-overlap semantic paraphrases remain a known limitation of lexical leakage checks.
3. **Asymmetric Information Access:** RAG baselines retrieve `top_k=3` raw chunks (`<= 12,000` chars) at query time; Engram relies solely on compressed LoRA weights and `EM` decomposition.
4. **Confidence & Abstention Mechanisms:** RAG abstains via a single-pass prompt instruction (`NOT_IN_CORPUS`); Engram combines `MEM` token-logprob polygraph thresholding (`confidence < 0.55` -> `low_confidence`) with `EM` Stage 2/3 orchestration.
