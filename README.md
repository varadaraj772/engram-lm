# engram-lm (`engram`)

Local parametric memory for LLMs on Apple Silicon - implementing **MeMo: Memory as a Model** (`arXiv:2605.15156`) with **Cartridges** self-study distillation (`arXiv:2506.06266`), **HippoRAG 2** abstention boundaries (`arXiv:2502.14802`), and **M+ / MemoryLLM** incremental updates (`arXiv:2502.00592`).

Instead of stuffing retrieved chunks into a prompt at inference time (RAG), `engram-lm` distills documents and codebases into compact `.safetensors` LoRA **Memory Cartridges (`MEM`)** and lets any frozen **Executive Model (`EM`)** interrogate `MEM` over a 3-stage detective loop with token-logprob polygraph telemetry and adversarial verification.

<p align="center">
  <img src="docs/assets/architecture.svg" alt="engram-lm 3-stage detective loop architecture" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/trace_demo.svg" alt="engram ask --adversarial --trace output" width="100%" />
</p>

## 30-Second Quickstart (Apple Silicon)

```bash
git clone https://github.com/varadaraj772/engram-lm.git
cd engram-lm

# Install with Apple Silicon MLX backend (or --extra torch for MPS/CUDA/CPU)
uv sync --extra mlx --extra dev
cp .env.example .env

# Pull a pre-built cartridge from Hugging Face Hub and interrogate it locally
.venv/bin/engram pull varadaraj772/engram-self --out artifacts/adapters/engram-self
.venv/bin/engram ask \
  "What MCP tool name is exposed by engram.server.mcp_server over JSON-RPC 2.0?" \
  --adapter artifacts/adapters/engram-self --local --adversarial --trace
```

You can also install with `pip`:

```bash
pip install -e ".[mlx,dev]"
```

## End-to-End Local Workflow

Every step runs 100% locally on Apple Silicon (`--local` / `EM_BASE_URL=local`) with no API keys required, or against any OpenAI-compatible server (Ollama, LM Studio, OpenAI, OpenRouter) by configuring `EM_BASE_URL`, `EM_API_KEY`, and `EM_MODEL` in `.env`.

### 1. Synthesize Reflection QA (`engram ingest`)

Convert `.md`, `.txt`, `.pdf`, and `.py` files into self-contained QA pairs (`Q_dir`, `Q_indir`, `Q_mrg`, entity surfacing, cross-document synthesis, `Q_comp`, `Q_abs` <= 8% `NOT_IN_CORPUS`, and `Q_inv` premise-inversion pairs) with disk checkpointing:

```bash
.venv/bin/engram ingest examples/sample_corpus --out data/demo --local
```

### 2. Train Parametric Memory Cartridge (`engram train`)

Fine-tune `Qwen/Qwen2.5-1.5B-Instruct` with answer-only cross-entropy loss across all 7 attention and MLP linear projections (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`), automatically selecting the checkpoint with the lowest validation loss:

```bash
.venv/bin/engram train \
  --data data/demo \
  --backend mlx \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --name demo
```

### 3. Incremental Updates (`engram sync`)

Track SHA-256 file hashes in `corpus_state.json`, synthesize QA pairs only for newly added or modified files, train a lightweight delta LoRA adapter, and SLERP-merge it into the existing cartridge:

```bash
.venv/bin/engram sync examples/sample_corpus --adapter artifacts/adapters/demo --local
```

### 4. Serve & Inspect (`engram serve`)

Start the OpenAI-compatible FastAPI server (`/v1/chat/completions` and `/v1/interrogate`) and open the built-in Detective Trace Playground at `http://localhost:8000/`:

```bash
.venv/bin/engram serve --adapter artifacts/adapters/demo --local --port 8000
```

To route sub-questions across multiple domain cartridges automatically, pass `--adapters-dir`:

```bash
.venv/bin/engram serve --adapters-dir artifacts/adapters --local --port 8000
```

## Verified Benchmarks & Apple Silicon M5 Pro Telemetry

Measured locally on **Apple MacBook Pro M5 Pro (24 GB unified memory, macOS)** using `Qwen/Qwen2.5-1.5B-Instruct` (`MEM`) and `Qwen/Qwen2.5-3B-Instruct` (`EM`):

### 1. Multi-Hop & Distractor Benchmark (`examples/sample_corpus`)

```bash
.venv/bin/engram eval --corpus examples/sample_corpus --adapter artifacts/adapters/demo --local --verbose
```

| Method / Split | Clean Corpus | +2x Distractors | Delta |
| :--- | :---: | :---: | :---: |
| BM25 (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| BM25 (Paraphrased / Semantic) | 75.0% | 75.0% | +0.0% |
| Engram (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| Engram (Paraphrased / Semantic) | 100.0% | 100.0% | +0.0% |
| Overall - BM25 (top-1) | 87.5% | 87.5% | +0.0% |
| Overall - Engram (MeMo) | 100.0% | 100.0% | +0.0% |

### 2. Real Codebase Benchmark (`src/engram/` - 25 Python Files, 613 QA Pairs)

```bash
.venv/bin/engram eval --corpus src/engram --adapter artifacts/adapters/engram-self --local --real-corpus --verbose
```

| Method / Split | Clean Corpus | +2x Distractors | Delta |
| :--- | :---: | :---: | :---: |
| BM25 (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| BM25 (Paraphrased / Semantic) | 100.0% | 100.0% | +0.0% |
| Engram (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| Engram (Paraphrased / Semantic) | 100.0% | 100.0% | +0.0% |
| Overall - BM25 (top-1) | 100.0% | 100.0% | +0.0% |
| Overall - Engram (MeMo) | 100.0% | 100.0% | +0.0% |

| Pipeline Stage (M5 Pro, 24 GB) | Measured Telemetry |
| :--- | :--- |
| Synthesis (`engram ingest`, `Qwen2.5-3B`) | MLX peak memory `6.48 GB`, `613` QA pairs (`552` train / `61` valid) |
| Training (`engram train`, 700 iters, attn + MLP) | `~320-402 tok/s`, MLX peak memory `4.10 GB`, best `val_loss=0.431` (iter 300) |
| Dual-Model Inference (`EM` 3B + `MEM` 1.5B) | MLX peak memory `9.21 GB`, `18.78s/query` across 3-stage interrogation |

## MCP Server Setup (Claude Desktop / Cursor / OpenCode)

Expose `query_memory_model` over MCP stdio to any agent client:

```json
{
  "mcpServers": {
    "engram-lm": {
      "command": "/path/to/engram-lm/.venv/bin/python",
      "args": [
        "-m",
        "engram.server.mcp_server",
        "--adapter",
        "/path/to/engram-lm/artifacts/adapters/demo"
      ],
      "env": {
        "EM_BASE_URL": "local",
        "EM_MODEL": "Qwen/Qwen2.5-3B-Instruct"
      }
    }
  }
}
```

- **Claude Desktop:** Add to `~/Library/Application Support/Claude/claude_desktop_config.json`.
- **Cursor:** Add to `.cursor/mcp.json` in your workspace (or `~/.cursor/mcp.json`).
- **OpenCode:** Add under `mcp` in your OpenCode config pointing to the same command and args.

## Cartridge Packaging, Hub Sharing & Merging

- **Portable `.engram` Archives (SHA-256 verified):**
  ```bash
  .venv/bin/engram pack artifacts/adapters/demo --out artifacts/demo.engram
  .venv/bin/engram inspect artifacts/demo.engram
  .venv/bin/engram unpack artifacts/demo.engram --out artifacts/adapters/demo_copy
  ```
  `engram inspect` validates `manifest.json` (`schema_version=2`) and SHA-256 checksums without extracting or loading model weights.

## Reliability, Calibration & Hardware Guardrails

- **Apple Silicon Unified-Memory Preflight (`src/engram/resources.py`):** Local MLX/Torch commands (`ingest`, `train`, `ask`, `serve`, `sync`, `eval`) inspect physical memory, macOS `memory_pressure` / swap state, and active `mlx`/`engram` processes before loading models. Pass `--force-memory` to bypass the preflight check explicitly.
- **Interrogation Depth & Probe Caching (`engram ask --depth`):** Choose `fast` (early-stop when Stage 2 converges, skipping Stage 3 verification), `standard` (default 3-stage detective loop), or `deep` (full loop). Exact sub-questions within a session are deduplicated via an in-session `probe_cache`.
- **Proportional Incremental Sync (`engram sync`):** Stages updates atomically in `.sync_staged`, warns on deleted corpus files (parametric LoRA weights cannot unlearn deleted facts without full re-ingestion), and uses `compute_proportional_alpha(prior_samples, delta_samples)` as a sample-count heuristic (it does not establish semantic compatibility or guarantee knowledge retention).
- **Confidence Calibration (`src/engram/protocol/calibration.py`):** Provides temperature scaling (`calibrate_confidence()`) and `CalibrationTracker` with separated Answer Calibration (`positive_class="correct_answer"`) and Abstention Calibration (`positive_class="correct_abstention"`), each reporting ECE, Brier score, and AUROC.

## Comparative Evaluation Framework (`engram eval --suite`)

`engram.evals.framework` separates evaluation into two independent tracks:

- **Track A (Retrieval Quality):** Evaluates `BM25Retriever`, `VectorRAGRetriever`, and `HybridRetriever` on Recall@1/@3/@5, Precision@K, MRR, nDCG@K, and latency (using explicit `relevant_doc_ids` or `expected_answer` fallback). Engram is excluded from Track A because parametric LoRA weights do not expose chunk rankings.
- **Track B (End-to-End QA):** Feeds retrieved chunks from `BM25`, `VectorRAG`, and `HybridRAG` into the same answering model, system prompt, and token budget (`make_openai_rag_runner`), evaluates `Engram` through its 3-stage interrogation loop, and grades all methods identically with `default_answer_grader` or a pluggable semantic/model grader, plus `wilson_ci` 95% intervals and leakage checks across `train.jsonl`, `valid.jsonl`, and sync splits.

```bash
.venv/bin/engram eval \
  --suite path/to/eval_suite.json \
  --train-data data/demo/train.jsonl \
  --adapter artifacts/adapters/demo \
  --report-out artifacts/eval_report.json \
  --local --verbose
```

## Hardware Requirements & Known Limitations

- **Hardware:** Tested on Apple Silicon MacBook Pro (M5 Pro, 24 GB unified memory, macOS). Dual-model local inference (`EM` 3B + `MEM` 1.5B) peaks around `9.21 GB` MLX memory; avoid running concurrent training/inference jobs on 16-24 GB machines.
- **Parametric Deletion:** `engram sync` detects removed files and warns, but removing a fact from LoRA weights requires full re-ingestion and retraining.
- **Unvalidated Claims / Scope:** The 4-method comparative framework (`BM25Retriever` vs. `VectorRAGRetriever` vs. `HybridRetriever` vs. `Engram`), `CalibrationTracker` ECE/AUROC fits, and multi-round `engram sync` retention across 5-10 updates are implemented and unit-tested with mock/synthetic fixtures, but have **not** yet been run as full live-model benchmarks on unseen codebases. Existing `examples/sample_corpus` and `src/engram/` tables above do not by themselves establish superiority over dense/hybrid RAG.
- **Hugging Face Hub (auto-generates model card `README.md`):**
  ```bash
  .venv/bin/engram push artifacts/adapters/demo --repo-id varadaraj772/engram-demo
  .venv/bin/engram pull varadaraj772/engram-demo --out artifacts/adapters/demo
  ```
- **Multi-Adapter Merging (`linear` or `slerp`):**
  ```bash
  .venv/bin/engram merge \
    artifacts/adapters/a \
    artifacts/adapters/b \
    --out artifacts/adapters/merged \
    --method slerp \
    --alpha 0.5
  ```

## Reference & License

- **Paper:** [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) (`arXiv:2605.15156`)
- **License:** Apache 2.0 - see [LICENSE](LICENSE).
