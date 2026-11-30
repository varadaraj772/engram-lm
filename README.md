# engram-lm (`engram`)

Local parametric memory for LLMs on Apple Silicon - implementing **MeMo: Memory as a Model** (`arXiv:2605.15156`), **Cartridges** self-study distillation (`arXiv:2506.06266`), **HippoRAG 2** abstention boundaries (`arXiv:2502.14802`), and **M+ / MemoryLLM** incremental updates (`arXiv:2502.00592`) without multi-GPU clusters or vector databases.

## Who `engram-lm` Is Built For

1. **Local-First Apple Silicon Builders:** Private, zero-vector-DB parametric memory running natively on M-series Macs via `mlx-lm` with 100% local synthesis, training, and interrogation.
2. **MCP & Agent Developers:** Portable `.safetensors` memory cartridges exposed over OpenAI-compatible HTTP (`/v1/chat/completions`, `/v1/interrogate`) and MCP stdio (`query_memory_model`) for Claude Desktop, Cursor, OpenCode, and custom agents.
3. **Domain & Air-Gapped Engineering Teams:** Multi-hop recall over dense technical specs, architecture docs, and compliance audits with zero distractor degradation and explicit `NOT_IN_CORPUS` boundary abstention.

## Architecture

```text
  Raw Corpus (.md, .txt, .pdf)
        |
        v  [engram ingest / engram sync --local] (Reflection QA + Q_comp + Q_abs)
  Self-Contained QA Dataset (train.jsonl / valid.jsonl)
        |
        v  [engram train --backend mlx] (Answer-only cross-entropy loss)
  Parametric Memory Model (MEM: Qwen2.5-1.5B + LoRA adapters.safetensors)
        ^
        |  Stateless probes (T = 0.0, with NOT_IN_CORPUS boundary)
        |
  Frozen Executive Model (EM: Local MLX or OpenAI-compatible API)
    ├── Stage 1: Grounding (Cast Wide)          -> K parallel atomic probes
    ├── Stage 2: Entity Identification (Converge) -> Bounded multi-turn narrowing
    └── Stage 3: Answer Seeking (Verify & Synth)  -> Final verification + trace
```

## Installation

Requires Python 3.11+ and `uv`:

```bash
# Apple Silicon (primary MLX backend)
uv sync --extra mlx --extra dev

# Cross-platform PyTorch fallback (MPS / CUDA / CPU)
# uv sync --extra torch --extra dev
```

## Quickstart (100% Local Apple Silicon)

```bash
cp .env.example .env

# 1. Synthesize Reflection QA pairs (direct, indirect, consolidated, surface, crossdoc, Q_comp, Q_abs)
.venv/bin/engram ingest examples/sample_corpus --out data/demo --local

# 2. Fine-tune local MEM LoRA adapter (rank=16, alpha=32, 300 iters)
.venv/bin/engram train --data data/demo --backend mlx --base-model Qwen/Qwen2.5-1.5B-Instruct --name demo

# 3. Interrogate MEM with full 3-stage trace
.venv/bin/engram ask \
  "Which cryptography protocol did the lead architect of Project Helios design before joining Meridian Labs?" \
  --adapter artifacts/adapters/demo --local --trace

# 4. Run Direct + Paraphrased Multi-Hop & Distractor Benchmark
.venv/bin/engram eval --corpus examples/sample_corpus --adapter artifacts/adapters/demo --local --verbose
```

For OpenAI-compatible servers (Ollama, LM Studio, OpenAI, OpenRouter), set `EM_BASE_URL`, `EM_API_KEY`, and `EM_MODEL` in `.env` and omit `--local`.

## Incremental Knowledge Updates (`engram sync`)

Update an existing `MEM` adapter as documents are added or edited without retraining on the full corpus from scratch:

```bash
.venv/bin/engram sync examples/sample_corpus --adapter artifacts/adapters/demo --local
```

`engram sync` hashes files in `corpus_state.json`, synthesizes QA pairs only for new or modified files, trains a lightweight delta LoRA adapter, and merges it into the existing adapter via SLERP (`merge_adapters(..., method="slerp")`).

## Multi-Adapter Merging (`engram merge`)

Combine two trained `MEM` LoRA adapters sharing the same base model using `linear` or `slerp` interpolation:

```bash
.venv/bin/engram merge \
  artifacts/adapters/corpus_a \
  artifacts/adapters/corpus_b \
  --out artifacts/adapters/merged \
  --method slerp \
  --alpha 0.5
```

## Interactive Detective Trace Playground & MCP Server

Start the HTTP server and open the built-in Detective Trace Playground at `http://localhost:8000/`:

```bash
.venv/bin/engram serve --adapter artifacts/adapters/demo --local --port 8000
```

- `GET /` - Interactive light-themed Detective Trace Playground for inspecting Stage 1, Stage 2, and Stage 3 in the browser.
- `POST /v1/interrogate` - Returns the grounded answer, justification, and full JSON trace.
- `POST /v1/chat/completions` - OpenAI-compatible chat completions endpoint.

Expose `query_memory_model` as an MCP stdio tool for AI agents:

```bash
.venv/bin/python -m engram.server.mcp_server --adapter artifacts/adapters/demo
```

## Verified Benchmark (`engram eval --verbose`)

Measured on Apple Silicon (M5 Pro, 24GB unified memory) with `Qwen/Qwen2.5-1.5B-Instruct` (`MEM`) and `Qwen/Qwen2.5-3B-Instruct` (`EM`):

| Method / Split | Clean Corpus | +2x Distractors | Delta |
| :--- | :---: | :---: | :---: |
| BM25 (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| BM25 (Paraphrased / Semantic) | 75.0% | 75.0% | +0.0% |
| Engram (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| Engram (Paraphrased / Semantic) | 100.0% | 100.0% | +0.0% |
| Overall - BM25 (top-1) | 87.5% | 87.5% | +0.0% |
| Overall - Engram (MeMo) | 100.0% | 100.0% | +0.0% |

## License

Apache 2.0 - see [LICENSE](LICENSE).
