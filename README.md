# engram-lm (`engram`)

**Local-first hybrid code & technical document retrieval with optional BGE-small ONNX semantic fusion and grounded one-shot QA.**

Engram v1.0.0 indexes Python codebases and technical documents (`.py`, `.md`, `.txt`, `.pdf`) into a crash-safe persistent index and retrieves relevant chunks using:

- **Default zero-ML-dependency retrieval**: **Dual-BM25 + Dual-Vector + Symbol-Targeted AST** (`CodeRetriever`), preserving exact technical identifiers (`snake_case`, `CamelCase`, `Class.method`) alongside normalized sub-tokens and resolving static Python `ast.parse` definitions and imports without executing indexed code.
- **Optional lazy-loaded semantic retrieval (`--semantic`)**: three-way Reciprocal Rank Fusion (`w_bm25=1.0`, `w_vec=1.0`, `w_dense=0.5`, `rrf_k=60`) adding `BAAI/bge-small-en-v1.5` via `onnxruntime` CPU execution, with persistent SHA-256 chunk embedding reuse.
- **Grounded one-shot QA (`engram ask --index`)**: single-pass synthesis with inline `[N]` citations and an **independent pre-synthesis raw-BM25 abstention safeguard**.

---

## What Engram Does and Does Not Do

**Engram does:**
- Build and incrementally sync crash-safe generation-based indexes (`CURRENT` pointer + `fsync` + atomic `os.replace`) with conservative duplicate-safe rename detection.
- Search code and docs completely offline without an LLM, MLX, PyTorch, or ONNX Runtime (`engram search`, `POST /v1/search`, MCP `search_index`).
- Answer questions from retrieved evidence in a single LLM pass with explicit source citations (`engram ask --index`, `POST /v1/ask`, MCP `ask_index`).

**Engram does not:**
- Execute indexed repository code (AST analysis is strictly static).
- Require `onnxruntime`, `tokenizers`, `mlx-lm`, or `torch` for default indexing and retrieval.
- Use parametric LoRA adapters for factual memory storage in the v1 retrieval-first workflow (controlled MRE-01/MRE-02 experiments showed LoRA QA SFT is unreliable as a standalone factual memory store; legacy `--adapter` commands remain available for backward compatibility).
- Use dense cosine similarity as an abstention confidence signal.

---

## Installation & Offline Setup

### Base installation (lexical + AST retrieval, HTTP API, MCP stdio)

```bash
git clone https://github.com/varadaraj772/engram-lm.git
cd engram-lm

uv sync --extra dev
# or: pip install -e ".[dev]"
```

### Optional extras

- **Optional semantic retrieval (`BAAI/bge-small-en-v1.5` ONNX)**:
  ```bash
  uv sync --extra semantic
  # or: pip install -e ".[semantic]"
  ```
- **Local Apple Silicon MLX synthesis (`--local`)**:
  ```bash
  uv sync --extra mlx
  ```

### Offline Operation

Default indexing and search require zero network access. When using `--semantic` offline, pre-cache `BAAI/bge-small-en-v1.5` (`tokenizer.json` and `onnx/model.onnx`) in your Hugging Face cache and set:

```bash
export HF_HUB_OFFLINE=1
```

If optional dependencies or cached model files are missing, Engram raises an explicit `SemanticDependencyError` or `SemanticModelError` instead of falling back silently.

---

## CLI Quickstart

```bash
# 1. Build a persistent index (no LLM or ONNX required)
.venv/bin/engram index path/to/repo --out artifacts/index

# 2. Incrementally sync changes (added, modified, deleted, renamed files)
.venv/bin/engram sync path/to/repo --index artifacts/index

# 3. Search without an LLM (JSON or Rich table)
.venv/bin/engram search "WorkerPool.dispatch_task" --index artifacts/index --top-k 8 --json

# 4. Ask a grounded question (local MLX/Torch or OpenAI-compatible endpoint)
.venv/bin/engram ask "How are tasks dispatched?" --index artifacts/index --local --json
```

Add `--semantic` to `index`, `sync`, `search`, or `ask` to enable optional `BAAI/bge-small-en-v1.5` three-way RRF and incremental `.npy` embedding caching.

---

## HTTP API & Playground

Start the FastAPI server in retrieval-first mode (no adapter required):

```bash
.venv/bin/engram serve --index artifacts/index --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the built-in **Grounded Retrieval & Legacy Detective Trace Playground**.

### Endpoints

- `GET /health` -> `{"status": "ok"}`
- `POST /v1/search` -> `SearchOutput`
  ```json
  {
    "query": "WorkerPool.dispatch_task",
    "top_k": 8,
    "semantic": false
  }
  ```
- `POST /v1/ask` -> `GroundedAnswer` (with `answer`, `abstained`, `bm25_raw_top1`, `citations`, `hits`)
  ```json
  {
    "query": "Which port is used for TLS termination?",
    "top_k": 8,
    "semantic": false,
    "local": true
  }
  ```
- Legacy routes `POST /v1/interrogate` and `POST /v1/chat/completions` remain active when `engram serve --adapter ...` is used, and return `503` when no legacy engine is configured.

---

## MCP stdio Server

Start the JSON-RPC 2.0 MCP stdio server (logs go to `stderr`; `stdout` is strictly JSON-RPC):

```bash
.venv/bin/python -m engram.server.mcp_server --index artifacts/index
```

### Exposed Tools

1. `search_index` — arguments: `query` (required), `index_dir`, `top_k` (default `8`), `semantic` (default `false`). Returns `content` (JSON text) and `structuredContent`.
2. `ask_index` — arguments: `query` (required), `index_dir`, `top_k` (default `8`), `semantic` (default `false`), `local`. Returns `content` and `structuredContent` with `abstained`, `bm25_raw_top1`, `citations`, and `hits`.
3. `query_memory_model` — legacy `--adapter` interrogation tool (returns a structured `isError` result if no adapter is configured).

---

## Configuration

Settings are loaded from environment variables or `.env` via `EngramSettings`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENGRAM_INDEX_DIR` | `artifacts/index` | Default persistent retrieval index directory |
| `EM_BASE_URL` | `local` | `"local"` for MLX/Torch, or an OpenAI-compatible base URL |
| `EM_API_KEY` | `local` | API key for OpenAI-compatible endpoints |
| `EM_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Model ID for grounded synthesis / EM |
| `HF_HUB_OFFLINE` | unset | Set to `1` to enforce offline Hugging Face cache usage |

---

## Abstention Behavior & Known Limitations

- **Raw-BM25 abstention threshold (`10.0`)**: Before invoking synthesis in `engram ask --index`, `/v1/ask`, or MCP `ask_index`, Engram checks the unsplit raw `BM25Retriever` top-1 score (`bm25_raw_top1 < 10.0`). Queries below `10.0` abstain immediately (`NOT_IN_CORPUS`, `abstained=true`) without calling the LLM.
- **Not universally calibrated**: `10.0` is a heuristic safeguard derived from multi-repository calibration experiments—not a universal probability. On very small corpora (under ~15 files) where BM25 IDF is compressed, or on short 1–2 token exact-symbol queries, `bm25_raw_top1` can fall below `10.0` and trigger conservative abstention in `ask`. Use `engram search` / `/v1/search` / `search_index` directly when inspecting short symbol lookups on small corpora.
- **BGE-small pooling assumption**: `OnnxBgeEncoder` assumes `BAAI/bge-small-en-v1.5` (`384`-dim CLS pooling + query instruction prefix).
- **Troubleshooting**:
  - `SemanticDependencyError`: install `engram-lm[semantic]`.
  - `SemanticModelError`: ensure `BAAI/bge-small-en-v1.5` is cached locally when running offline.
  - HTTP `404` / MCP `FileNotFoundError`: run `engram index <corpus_dir> --out <index_dir>` before searching or asking.
