# engram-lm (`engram`)

**Local-first retrieval and grounded one-shot Q&A for Python codebases and technical documentation.**

Engram (`v1.0.0`) indexes `.py`, `.md`, `.txt`, and `.pdf` files into a crash-safe local index and exposes the same retrieval and Q&A pipeline across **CLI**, **HTTP API**, and **MCP stdio**—without requiring a vector database, Docker service, or local ML model runtime just to index and search.

---

## Why Engram Exists

Developers and coding agents navigating an unfamiliar or private repository usually hit a gap between existing tools:

- **`grep` / `ripgrep`** find exact strings and regular expressions quickly, but they do not rank multi-term natural-language queries or resolve Python `import` and `Class.method` definitions across files.
- **Dedicated code-search servers (`Zoekt`, Sourcegraph)** excel at multi-repository regex and symbol search, but require running separate indexing/web services and do not provide built-in grounded Q&A or abstention.
- **General-purpose RAG frameworks (`LlamaIndex`, `LangChain`)** give you building blocks, but leave you to assemble identifier-preserving tokenization, AST resolution, persistent atomic sync, abstention thresholds, and HTTP/MCP serving yourself.
- **Naive RAG wrappers** feed weak retrieval hits straight into an LLM prompt, causing confident hallucinations when the corpus lacks the answer.

Engram provides a single, ready-to-run local package that combines **identifier-preserving lexical + character-ngram vector retrieval**, **static Python AST resolution**, **optional BGE-small ONNX semantic fusion**, and an **independent pre-synthesis raw-BM25 abstention gate**.

---

## Quick Start

Requires **Python 3.11+**.

```bash
git clone https://github.com/varadaraj772/engram-lm.git
cd engram-lm

# Option A: with uv (creates .venv; run commands via `uv run engram ...`)
uv sync --extra dev

# Option B: with pip inside your own activated virtual environment (run `engram ...`)
pip install -e .
```

### 1. Index a repository and search (no LLM or ONNX runtime required)

```bash
uv run engram index examples/sample_corpus --out /tmp/engram-idx --json
uv run engram search "Project Helios Aegis" --index /tmp/engram-idx --top-k 2 --json
```

Actual captured output from `v1.0.0` on `examples/sample_corpus` (4 files; `text` fields omitted from `hits` for brevity):

```json
{
  "query": "Project Helios Aegis",
  "index_dir": "/tmp/engram-idx",
  "generation_id": "7606b5c5430a41eb",
  "semantic_enabled": false,
  "bm25_raw_top1": 0.4529,
  "abstention_recommended": true,
  "hits": [
    {
      "chunk_index": 2,
      "doc_id": "5f517d0a6929",
      "title": "Cryptography Research Dossier — Dr. Lukas Meyer",
      "score": 0.8352,
      "ast_injected": false
    },
    {
      "chunk_index": 1,
      "doc_id": "ce1adbaecb83",
      "title": "Project Helios Hardware Architecture Memo",
      "score": 0.6384,
      "ast_injected": false
    }
  ]
}
```

*Note why `abstention_recommended` is `true` here: `examples/sample_corpus` has only 4 files, which compresses BM25 IDF and keeps `bm25_raw_top1` (`0.4529`) below the `10.0` synthesis gate. See [Limitations & Trade-Offs](#limitations--trade-offs).*

### 2. Ask a grounded question (requires a local or OpenAI-compatible LLM)

Ground-truth synthesis (`--local`) requires installing `--extra mlx` (Apple Silicon) or `--extra torch` (`torch` + `transformers`) and having a compatible chat model cached locally (default `EM_MODEL=Qwen/Qwen2.5-3B-Instruct`). Alternatively, point `EM_BASE_URL` (plus `EM_API_KEY` and `EM_MODEL`) at an external OpenAI-compatible server such as Ollama or LM Studio and omit `--local`:

```bash
# Local Apple Silicon MLX / Torch (requires --extra mlx or --extra torch)
uv run engram ask "How are background tasks dispatched?" --index artifacts/index --local --json

# Or with an OpenAI-compatible endpoint (e.g., Ollama / LM Studio)
EM_BASE_URL=http://127.0.0.1:11434/v1 EM_API_KEY=ollama EM_MODEL=qwen2.5:3b \
  uv run engram ask "How are background tasks dispatched?" --index artifacts/index --json
```

Illustrative output when evidence passes the pre-synthesis gate (`bm25_raw_top1 >= 10.0`):

```json
{
  "query": "How are background tasks dispatched?",
  "answer": "Tasks are routed through WorkerPool.dispatch_task [1].",
  "abstained": false,
  "bm25_raw_top1": 14.82,
  "semantic_enabled": false,
  "citations": [
    { "ref": 1, "doc_id": "a1b2c3d4e5f6", "title": "worker", "chunk_index": 0, "score": 0.912 }
  ]
}
```

When `bm25_raw_top1 < 10.0`, `engram ask` returns `"answer": "NOT_IN_CORPUS"` (`"abstained": true`) **without calling the LLM**.

---

## Part of the Developer Context Toolkit

I maintain two independent, complementary local-first tools for codebases and AI coding agents:

- **[engram-lm](https://github.com/varadaraj772/engram-lm)** — Hybrid code and technical-document retrieval (`.py`, `.md`, `.txt`, `.pdf`), static Python AST definition/import resolution, raw-BM25 abstention, and grounded one-shot Q&A with `[N]` citations over CLI, HTTP, and MCP.
- **[ast-squeeze-mcp](https://github.com/varadaraj772/ast-squeeze-mcp)** — Tree-sitter SQLite/FTS5 symbol and call-graph indexing (Python, TypeScript/TSX, JavaScript), symbol-body slicing (`get_symbol_body`), caller/callee and reverse-BFS blast-radius analysis (`find_callers`, `find_callees`, `analyze_blast_radius`), and deterministic command-output/JSON compression with `tiktoken` token-savings telemetry (`run_compact_cmd`, `get_token_savings`).

Neither tool depends on or wraps the other; they solve different stages of an agent's workflow:

1. **Find relevant files, docs, or architectural context with Engram**: use `search_index` or `ask_index` when an agent needs to locate where a feature is implemented or read Markdown/PDF design docs alongside Python code.
2. **Inspect exact symbols and dependency impact with AST Squeeze MCP**: once a symbol is identified, use `get_symbol_body`, `find_callers`, `find_callees`, or `analyze_blast_radius` to pull bounded implementation slices and trace call-graph impact without reading whole files.

---

## How It Works

```mermaid
flowchart LR
    FILES["Source Files<br/>.py, .md, .txt, .pdf"] --> IDX["IndexStore<br/>SHA-256 sync + 1000/100 chunks<br/>+ static Python ast.parse"]
    IDX -->|"fsync + atomic CURRENT"| DISK[("Persisted Generation<br/>+ optional .npy BGE cache")]

    Q["Query"] --> LEX["Dual-BM25 + Dual-Vector<br/>(exact + split tokens + 4-grams)"]
    Q -.->|"optional --semantic"| BGE["BGE-small ONNX<br/>(w_dense = 0.5)"]
    Q --> RAW["Raw Unsplit BM25 Top-1"]

    DISK --> LEX
    DISK -.-> BGE
    LEX --> FUSE["Default: Normalized Score Fusion<br/>or --semantic: 3-Way RRF<br/>+ Python AST Injection (<= 2)"]
    BGE -.-> FUSE

    RAW -->|"score < 10.0"| ABS["NOT_IN_CORPUS<br/>(LLM skipped)"]
    RAW -->|"score >= 10.0"| QA["Single-Pass Grounded QA<br/>([N] citations)"]
    FUSE --> QA
```

Key engineering choices:

- **Dual-emission tokenization (`dual_emit_tokens`)**: Emits both exact lowercased identifiers (`workerpool`, `dispatch_task`) and split snake/camel parts + conservative prose stems (`worker`, `pool`, `dispatch`, `task`) so exact symbol lookups are preserved while natural-language queries match compound names.
- **Normalized score fusion by default; three-way RRF with `--semantic`**: Default retrieval is **not** RRF—`HybridRetriever` combines `DualBM25Retriever` and `DualVectorRetriever` via `0.5 * norm_bm25 + 0.5 * norm_vec` (`vector_threshold=0.12`). Only when `--semantic` is enabled does `CodeRetriever` switch to three-way Reciprocal Rank Fusion (`rrf_k=60`, `w_bm25=1.0`, `w_vec=1.0`, `w_dense=0.5`).
- **Static Python AST injection**: Parses `.py` files with `ast.parse` (zero code execution) to resolve `Class.method` references and `from ... import ...` targets (including relative imports and aliases) from top candidate files, injecting up to `2` definition chunks into `top_k`.
- **Decoupled abstention**: Normalized fusion/RRF scores and dense cosine similarities stay relatively high on out-of-domain queries. Engram evaluates abstention solely from the raw unsplit `BM25Retriever` top-1 score (`< 10.0`) before invoking synthesis.
- **Crash-safe persistence**: `IndexStore` writes each generation to a staging directory with `os.fsync`, atomically swaps `CURRENT` via `os.replace`, and infers renames conservatively only on unique 1-to-1 SHA-256 matches.

For the full 10-stage walkthrough, see [docs/architecture.md](docs/architecture.md).

---

## Comparison With Existing Tools

These tools occupy different categories—search utilities, coding assistants, and composable RAG libraries. Labels indicate **Yes**, **Partial**, **Optional**, **No**, or **Not verified**.

| Tool | Primary Purpose | Retrieval Approach | Symbol / AST Awareness | Document Support | Semantic Retrieval | Grounded Q&A | Pre-Synthesis Abstention | Local / Offline | Agent / Interface Support | Setup & Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Engram (`engram-lm`)** | Local code/doc retrieval & grounded QA | Dual-BM25 + Dual-Vector score fusion (`0.5/0.5`); optional BGE-small 3-way RRF | **Partial** (Python static `ast.parse` defs/imports/methods) | **Yes** (`.py`, `.md`, `.txt`, `.pdf`) | **Optional** (`--semantic` BGE-small ONNX) | **Yes** (single-pass `[N]` citations) | **Yes** (raw-BM25 `< 10.0` gate) | **Yes** (search offline; QA local or API) | **Yes** (CLI, FastAPI HTTP, MCP stdio) | Python package; no DB/daemon; ONNX/MLX optional |
| **[ripgrep](https://github.com/BurntSushi/ripgrep)** | Fast line-oriented regex/literal search | Finite automata + SIMD literal/regex scan | **No** | **Yes** (plain text files) | **No** | **No** | **No** | **Yes** | **Partial** (CLI + `--json`) | Single Rust binary |
| **[Zoekt](https://github.com/sourcegraph/zoekt)** | Multi-repo sub-50ms code search | Positional trigram index + regex verification | **Yes** (Universal Ctags symbol ranking) | **Yes** (indexed repo files) | **No** | **No** (standalone Zoekt) | **No** | **Yes** (self-hosted) | **Partial** (CLI/HTTP UI; community MCP bridges; [Sourcegraph MCP](https://sourcegraph.com/docs/api/mcp) in Enterprise) | Go binaries + Ctags (or Docker) |
| **[Aider](https://aider.chat/docs/repomap.html)** | Terminal AI pair-programming | Tree-sitter + PageRank repo map + chat context | **Yes** (multi-language `tree-sitter`) | **Partial** (files added to chat) | **No** | **Partial** (interactive code editing/chat) | **Not verified** | **Optional** (local LLM providers) | **Partial** (CLI coding agent) | Python CLI + `tree-sitter` + LLM |
| **[Continue](https://github.com/continuedev/continue)** | IDE & CLI AI coding agent (`Agent Mode`, `cn`) | Agent file/search tools + `.continue/rules` + MCP (`@Codebase` / `@Docs` deprecated) | **Partial** (IDE/agent tools; MCP-extensible) | **Partial** (workspace files, `.continue/rules`, MCP) | **Optional** (legacy/via MCP or external providers) | **Partial** (interactive agent/chat) | **Not verified** | **Optional** (Ollama / local models) | **Partial** (IDE extension + CLI + MCP *client*) | IDE extension or CLI + LLM |
| **[LlamaIndex](https://docs.llamaindex.ai/)** | Composable Python RAG framework | User-assembled vector, BM25, hybrid retrievers | **Partial** (`CodeSplitter` via `tree-sitter`) | **Yes** (broad loader ecosystem) | **Yes** (user-configured) | **Optional** (`QueryEngine`) | **Optional** (user-implemented) | **Optional** (user-configured) | **No** (library; user builds CLI/API/MCP) | Python framework + store/LLM integrations |
| **[LangChain](https://python.langchain.com/docs/concepts/retrievers/)** | Composable LLM & RAG framework | User-assembled `Retriever` & LCEL chains | **Partial** (language text splitters) | **Yes** (broad loader ecosystem) | **Yes** (user-configured) | **Optional** (user-assembled) | **Optional** (user-implemented) | **Optional** (user-configured) | **No** (library; user builds CLI/API/MCP) | Python/JS framework + integrations |

**When to choose Engram vs. alternatives:**
- Choose **Engram** when you want a self-contained local index across Python code *and* Markdown/PDF docs with ranked hybrid retrieval, Python AST symbol resolution, an explicit abstention gate, and out-of-the-box CLI, HTTP, and MCP interfaces.
- Choose **ripgrep** for instant literal/regex line matches; **Zoekt / Sourcegraph** for large multi-repo code search; **Aider / Continue** for interactive code editing; **LlamaIndex / LangChain** when building a custom multi-source RAG pipeline.

---

## Practical Use Cases

- **Onboarding onto an unfamiliar repository**: run `engram index` once, then query behaviors or entry points with `engram search`.
- **Tracing Python symbols and imports**: search `Class.method` or cross-module symbol names and let static AST resolution surface definition chunks.
- **Unified code + docs lookup**: index `.py` modules alongside `.md`, `.txt`, and `.pdf` specs in one index.
- **Private codebase Q&A**: run `engram ask --index ... --local` on Apple Silicon (or point `EM_BASE_URL` at Ollama/LM Studio) with pre-synthesis abstention on unsupported questions.
- **Agent context over MCP**: connect `engram.server.mcp_server` to an MCP client (such as Claude Desktop, Continue Agent Mode, or OpenCode) to give agents `search_index` and `ask_index`.

---

## Installation, CLI, HTTP API & MCP

### Installation Extras

```bash
# Base package (Dual-BM25, Dual-Vector, static Python AST, CLI, FastAPI, MCP stdio)
uv sync --extra dev

# Optional: BGE-small ONNX semantic retrieval (--semantic)
uv sync --extra semantic

# Optional: Apple Silicon local MLX synthesis (`--local`)
uv sync --extra mlx

# Optional: PyTorch / Transformers synthesis (`--local` fallback on CPU/CUDA/MPS)
uv sync --extra torch
```

Base dependencies include `numpy`, `rank-bm25`, `pydantic`, `typer`, `fastapi`, `uvicorn`, `pypdf`, `openai`, `safetensors`, and `huggingface-hub`. **No local ML model runtime (`onnxruntime`, `tokenizers`, `mlx-lm`, or `torch`) is required or imported for default indexing and search.**

### HTTP API (`engram serve`)

Start the server against a persistent index (no adapter required):

```bash
uv run engram serve --index artifacts/index --host 127.0.0.1 --port 8000
```

```bash
# Search over HTTP
curl -s -X POST http://127.0.0.1:8000/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "WorkerPool.dispatch_task", "top_k": 4, "semantic": false}'

# Grounded one-shot Q&A over HTTP
curl -s -X POST http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How are background tasks dispatched?", "top_k": 8, "semantic": false, "local": true}'
```

### CLI Reference

| Command | Purpose |
| :--- | :--- |
| `engram index <corpus_dir> [--out <index_dir>] [--semantic] [--json]` | Build a persistent generation-backed index |
| `engram sync <corpus_dir> --index <index_dir> [--semantic] [--json]` | Incrementally sync additions, edits, deletions, and unique renames |
| `engram search "<query>" --index <index_dir> [--top-k 8] [--semantic] [--json]` | Search offline without an LLM or ML runtime |
| `engram ask "<query>" --index <index_dir> [--top-k 8] [--local] [--semantic] [--json]` | Grounded one-shot Q&A with `[N]` citations and pre-synthesis abstention |
| `engram serve --index <index_dir> [--host 127.0.0.1] [--port 8000]` | Start FastAPI server (`/` Playground, `/health`, `/v1/search`, `/v1/ask`) |

Legacy `--adapter` commands (`ingest`, `train`, `eval`, `pack`, `unpack`, `merge`, `push`, `pull`, `ask --adapter`, `sync --adapter`) remain available for backward compatibility.

### MCP Client Configuration (`stdio`)

Diagnostics are written to `stderr`; `stdout` emits strictly newline-delimited JSON-RPC 2.0.

```json
{
  "mcpServers": {
    "engram": {
      "command": "/absolute/path/to/engram-lm/.venv/bin/python",
      "args": [
        "-m",
        "engram.server.mcp_server",
        "--index",
        "/absolute/path/to/your/project/artifacts/index"
      ]
    }
  }
}
```

Exposed tools:
- `search_index`: `query` (required), `index_dir`, `top_k` (default `8`), `semantic` (default `false`) -> `content` + `structuredContent`
- `ask_index`: `query` (required), `index_dir`, `top_k` (default `8`), `semantic` (default `false`), `local` -> `content` + `structuredContent`
- `query_memory_model`: legacy `--adapter` tool

### Configuration (`EngramSettings` / `.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENGRAM_INDEX_DIR` | `artifacts/index` | Default persistent retrieval index directory |
| `EM_BASE_URL` | `local` | `"local"` for MLX/Torch, or an OpenAI-compatible base URL (Ollama, LM Studio, OpenAI) |
| `EM_API_KEY` | `local` | API key for OpenAI-compatible endpoints |
| `EM_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Model ID for grounded synthesis / EM |
| `HF_HUB_OFFLINE` | unset | Set to `1` to enforce local Hugging Face cache usage |

---

## Privacy, Offline Operation & Network Access

- **Indexing & default search (`engram index`, `engram sync --index`, `engram search`, `/v1/search`, `search_index`)**: run 100% offline with zero network calls.
- **Optional `--semantic` mode**: `OnnxBgeEncoder` defaults to `local_files_only=True` and does **not** automatically download weights at runtime from the CLI/API/MCP. Pre-cache the exact two files required by `OnnxBgeEncoder` (`tokenizer.json` and `onnx/model.onnx` from `BAAI/bge-small-en-v1.5`) while online, then set `HF_HUB_OFFLINE=1`:
  ```bash
  uv run python -c "from huggingface_hub import hf_hub_download; hf_hub_download('BAAI/bge-small-en-v1.5', 'tokenizer.json'); hf_hub_download('BAAI/bge-small-en-v1.5', 'onnx/model.onnx')"
  ```
- **Grounded Q&A (`ask`, `/v1/ask`, `ask_index`)**: runs offline with `--local` once the chat model is cached; otherwise connects to the configured `EM_BASE_URL` endpoint.

---

## Limitations & Trade-Offs

- **Raw-BM25 abstention threshold (`10.0`)**: `bm25_raw_top1 < 10.0` is a heuristic pre-synthesis safeguard, **not a universally calibrated probability**. On small corpora (roughly under 15 files) where BM25 IDF is compressed, or on short 1–2 token symbol queries, `bm25_raw_top1` can fall below `10.0` and cause `ask` to abstain even when `search` ranks the right chunk #1. Use `search` directly for short symbol lookups on small corpora.
- **Python-only static AST resolution**: `ast.parse` extracts definitions, class methods, and `from ... import ...` targets for `.py` files only. `.md`, `.txt`, and `.pdf` files are indexed lexically and optionally semantically without AST edges.
- **Optional semantic resource cost**: `--semantic` requires `onnxruntime` and `tokenizers`. On our 3,003-chunk CRB-04 corpus on Apple M5 Pro, cold ONNX encoding took `~39.4s–40.2s` and raised process `ru_maxrss` to `~956 MB–1.05 GB` (vs `3.1 ms` warm cache reload).
- **BGE-small model assumption**: `OnnxBgeEncoder` assumes `BAAI/bge-small-en-v1.5` (`384`-dim CLS pooling + query instruction prefix).
- **Troubleshooting**:
  - `SemanticDependencyError`: install `engram-lm[semantic]`.
  - `SemanticModelError`: pre-cache `BAAI/bge-small-en-v1.5` (`tokenizer.json`, `onnx/model.onnx`) when running offline.
  - HTTP `404` / MCP `FileNotFoundError`: run `engram index <corpus_dir> --out <index_dir>` first.

---

## Internal Benchmarks

Evaluated internally on **CRB-04** (frozen 2-repository Python benchmark: `anyio 4.16.0` + `pypdf 7.2.0`, `102` files, `3,003` chunks, `40` evaluation queries; [experiments/crb04/results_stage_b.json](experiments/crb04/results_stage_b.json)):

| Variant | Recall@5 | Recall@8 | MRR | nDCG@8 | Mean Query Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dual_ast` (default) | `0.925` | `0.975` | `0.6417` | `0.7259` | `3.67 ms` |
| `three_way_rrf_ast` (`--semantic`) | `0.950` | `0.975` | `0.7008` | `0.7702` | `7.12 ms` |

Category `Recall@8` for default `dual_ast`: `exact_symbol = 1.0` (8/8), `import_edge = 1.0` (8/8), `call_edge = 1.0` (8/8), `nl_no_symbol = 0.9375` (15/16).

*Scope & limitations: These are internal benchmark results on two Python libraries designed during development. They are not independent cross-tool benchmarks against ripgrep, Zoekt, Aider, Continue, LlamaIndex, or LangChain.*

---

## References

- [docs/architecture.md](docs/architecture.md) — detailed 10-stage retrieval & QA pipeline
- [CHANGELOG.md](CHANGELOG.md) — `v1.0.0` release notes
- [ast-squeeze-mcp](https://github.com/varadaraj772/ast-squeeze-mcp) — companion MCP server for Tree-sitter symbol slicing, call-graph traversal, and log compression
- External references: [ripgrep](https://github.com/BurntSushi/ripgrep), [Zoekt](https://github.com/sourcegraph/zoekt), [Sourcegraph MCP](https://sourcegraph.com/docs/api/mcp), [Aider Repo Map](https://aider.chat/docs/repomap.html), [Continue](https://github.com/continuedev/continue), [LlamaIndex](https://docs.llamaindex.ai/), [LangChain Retrievers](https://python.langchain.com/docs/concepts/retrievers/)
