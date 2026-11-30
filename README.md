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
  .venv/bin/engram unpack artifacts/demo.engram --out artifacts/adapters/demo_copy
  ```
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
