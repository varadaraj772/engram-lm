# engram-lm (`engram`)

Local parametric memory for LLMs on Apple Silicon - implementing **MeMo: Memory as a Model** (`arXiv:2605.15156`), **Cartridges** self-study distillation (`arXiv:2506.06266`), **HippoRAG 2** abstention boundaries (`arXiv:2502.14802`), and **M+ / MemoryLLM** incremental updates (`arXiv:2502.00592`) without multi-GPU clusters or vector databases.

## Who `engram-lm` Is Built For

1. **Local-First Apple Silicon Builders:** Private, zero-vector-DB parametric memory running natively on M-series Macs via `mlx-lm` with 100% local synthesis, training, and interrogation.
2. **MCP & Agent Developers:** Portable `.safetensors` / `.engram` memory cartridges exposed over OpenAI-compatible HTTP (`/v1/chat/completions`, `/v1/interrogate`) and MCP stdio (`query_memory_model`) for Claude Desktop, Cursor, OpenCode, and custom agents.
3. **Domain & Air-Gapped Engineering Teams:** Multi-hop recall over dense technical specs, codebases, and compliance audits with zero distractor degradation, polygraph token-confidence telemetry, and explicit `NOT_IN_CORPUS` boundary abstention.

## Architecture

```text
  Raw Corpus (.md, .txt, .pdf, .py)
        |
        v  [engram ingest / engram sync --local] (Reflection QA + Q_comp + Q_abs + Q_inv)
  Self-Contained QA Dataset (train.jsonl / valid.jsonl)
        |
        v  [engram train --backend mlx] (Answer-only loss + best-val checkpoint)
  Parametric Memory Model (MEM: Qwen2.5-1.5B + LoRA adapters.safetensors)
        ^
        |  Stateless probes (T = 0.0, token-logprob polygraph + NOT_IN_CORPUS)
        |
  Frozen Executive Model (EM: Local MLX or OpenAI-compatible API)
    ├── Stage 1: Grounding (Cast Wide)          -> K parallel atomic probes
    ├── Stage 2: Entity Identification (Converge) -> Bounded loop + --adversarial traps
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

# 1. Synthesize Reflection QA pairs
.venv/bin/engram ingest examples/sample_corpus --out data/demo --local

# 2. Fine-tune local MEM LoRA adapter (rank=16, alpha=32, 150 iters, best-val selection)
.venv/bin/engram train --data data/demo --backend mlx --base-model Qwen/Qwen2.5-1.5B-Instruct --name demo

# 3. Interrogate MEM with polygraph confidence, adversarial traps, and 3-stage trace
.venv/bin/engram ask \
  "Which cryptography protocol did the lead architect of Project Helios design before joining Meridian Labs?" \
  --adapter artifacts/adapters/demo --local --adversarial --trace

# 4. Run Direct + Paraphrased Multi-Hop & Distractor Benchmark
.venv/bin/engram eval --corpus examples/sample_corpus --adapter artifacts/adapters/demo --local --verbose
```

For OpenAI-compatible servers (Ollama, LM Studio, OpenAI, OpenRouter), set `EM_BASE_URL`, `EM_API_KEY`, and `EM_MODEL` in `.env` and omit `--local`.

## Portable Cartridges, Hub Sharing & Multi-Cartridge Routing

- **Incremental Updates (`engram sync`):**
  ```bash
  .venv/bin/engram sync examples/sample_corpus --adapter artifacts/adapters/demo --local
  ```
- **Multi-Adapter Merging (`engram merge`):**
  ```bash
  .venv/bin/engram merge artifacts/adapters/a artifacts/adapters/b --out artifacts/adapters/merged --method slerp --alpha 0.5
  ```
- **Portable `.engram` Archives (`engram pack` / `engram unpack`):**
  ```bash
  .venv/bin/engram pack artifacts/adapters/demo --out artifacts/demo.engram
  .venv/bin/engram unpack artifacts/demo.engram --out artifacts/adapters/demo_copy
  ```
- **Hugging Face Hub (`engram push` / `engram pull`):**
  ```bash
  .venv/bin/engram push artifacts/adapters/demo --repo-id your-user/engram-demo
  .venv/bin/engram pull your-user/engram-demo --out artifacts/adapters/demo
  ```
- **Hot-Swappable Multi-Cartridge Router (`--adapters-dir`):**
  ```bash
  .venv/bin/engram serve --adapters-dir artifacts/adapters --local --port 8000
  ```

## MCP Setup (Claude Desktop / Cursor / OpenCode)

Add `engram-lm` as an MCP stdio server exposing `query_memory_model` to your coding or desktop agent:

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

- **Claude Desktop:** Paste into `~/Library/Application Support/Claude/claude_desktop_config.json`.
- **Cursor:** Paste into `.cursor/mcp.json` in your workspace (or `~/.cursor/mcp.json`).
- **OpenCode:** Add under `mcp` in your OpenCode config pointing to the same command and args.

Start the HTTP server and open the built-in Detective Trace Playground at `http://localhost:8000/`:

```bash
.venv/bin/engram serve --adapter artifacts/adapters/demo --local --port 8000
```

## Real Apple Silicon M5 Pro Telemetry & Benchmarks

Measured locally on **Apple MacBook Pro M5 Pro (24 GB unified memory, macOS)** using `Qwen/Qwen2.5-1.5B-Instruct` (`MEM`) and `Qwen/Qwen2.5-3B-Instruct` (`EM`):

### 1. Multi-Hop & Distractor Benchmark (`examples/sample_corpus`)

| Method / Split | Clean Corpus | +2x Distractors | Delta |
| :--- | :---: | :---: | :---: |
| BM25 (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| BM25 (Paraphrased / Semantic) | 75.0% | 75.0% | +0.0% |
| Engram (Direct Multi-Hop) | 100.0% | 100.0% | +0.0% |
| Engram (Paraphrased / Semantic) | 100.0% | 100.0% | +0.0% |
| Overall - BM25 (top-1) | 87.5% | 87.5% | +0.0% |
| Overall - Engram (MeMo) | 100.0% | 100.0% | +0.0% |

### 2. Real Codebase Scaling (`src/engram/` - 25 Python Files, 613 Synthesized QA Pairs)

| Stage | Measured M5 Pro Telemetry |
| :--- | :--- |
| Synthesis (`engram ingest`, `Qwen2.5-3B`) | `613` QA pairs (`552` train / `61` valid), MLX peak memory `6.48 GB` |
| LoRA Training (`engram train`, 700 iters, attn + MLP) | `~55s` (`~350 tok/s`), MLX peak memory `4.10 GB`, best `val_loss=0.431` (iter 300) |
| Live Eval (`engram eval --real-corpus`, 4 queries) | **`100.0%` accuracy** (`Clean` & `+2x Distractors`), MLX peak memory `9.21 GB` |

## License

Apache 2.0 - see [LICENSE](LICENSE).
