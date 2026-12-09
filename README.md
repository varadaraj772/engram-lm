# engram-lm (`engram`)

**Local-first code and technical-document retrieval with static Python AST resolution, optional BGE-small ONNX semantic fusion, and grounded one-shot Q&A.**

Engram (`v1.0.0`) indexes `.py`, `.md`, `.txt`, and `.pdf` files into a crash-safe local index and gives you three ways to use it—**CLI**, **HTTP API**, and **MCP stdio**—without requiring vector databases, PyTorch, or an LLM just to search.

---

## Why Engram Exists

Developers exploring an unfamiliar or private codebase usually hit a gap between existing tools:

- **`grep` / `ripgrep`** are fast for exact strings and regex, but they do not rank multi-term natural-language queries or resolve `import` / `Class.method` definitions across files.
- **Heavyweight code-search servers or full RAG frameworks** require running Docker services, vector databases, or writing custom chunking, fusion, and abstention glue code.
- **Naive LLM RAG wrappers** often stuff noisy chunks into a prompt and hallucinate when the repository does not actually contain the answer.

Engram fills that middle ground: a lightweight, self-contained Python package that pairs **identifier-preserving lexical/vector retrieval** and **static Python AST resolution** with an **explicit pre-synthesis abstention gate** (`NOT_IN_CORPUS` when raw BM25 evidence is weak).

---

## What You Can Do With Engram

- **Understand an unfamiliar repository**: search by behavior or symbol name and inspect ranked, `1000`-character chunks with source IDs.
- **Trace symbols and imports**: resolve `Class.method` calls, `import` aliases, and relative Python imports statically (without executing repository code).
- **Search technical documentation alongside code**: index `.md`, `.txt`, `.pdf`, and `.py` files in one unified index.
- **Ask grounded questions about a private codebase**: run a single synthesis pass (local MLX/Torch or any OpenAI-compatible endpoint) with `[1]`, `[2]` citations—and abstain before calling the LLM when evidence is insufficient.
- **Give MCP-compatible agents repository context**: expose `search_index` and `ask_index` over `stdio` JSON-RPC 2.0.

### When *not* to use Engram

- Use **`ripgrep`** or your IDE search when you already know the exact literal string or regex and want line-level matches in milliseconds.
- Use **`Zoekt` / Sourcegraph** for multi-million-line, multi-repository regex and Universal Ctags search across an organization.
- Use **`Aider` / `Continue`** when you want an interactive coding agent that edits files in your terminal or IDE.

---

## Example Usage (CLI)

Every command below is verified against `engram-lm v1.0.0`:

```bash
# 1. Build a crash-safe persistent index (no LLM, MLX, or ONNX required)
.venv/bin/engram index path/to/repo --out artifacts/index

# 2. Incrementally sync file additions, edits, deletions, and renames
.venv/bin/engram sync path/to/repo --index artifacts/index

# 3. Search code & docs offline without an LLM (human-readable table or --json)
.venv/bin/engram search "WorkerPool.dispatch_task" --index artifacts/index --top-k 8 --json

# 4. Ask a grounded question (local MLX/Torch or OpenAI-compatible endpoint)
.venv/bin/engram ask "How are background tasks dispatched?" --index artifacts/index --local --json
```

Add `--semantic` to `index`, `sync`, `search`, or `ask` to enable optional `BAAI/bge-small-en-v1.5` ONNX three-way fusion and incremental `.npy` embedding caching.

---

## How It Works

```text
  Corpus (.py, .md, .txt, .pdf)
        │
        ▼
  IndexStore (generation dirs + fsync + atomic CURRENT swap + SHA-256 sync)
        ├── Chunks (1000 chars, 100 overlap)
        ├── Static Python AST (ast.parse: defs, classes, methods, relative/alias imports)
        └── Optional .npy BGE-small cache (reused by chunk content hash)
        │
        ▼
  CodeRetriever.search(query, top_k=8)
        ├── Dual-BM25 (raw + identifier-split tokens) ──┐
        ├── Dual-Vector (TF-IDF + 4-char n-grams)     ──┼─► RRF Fusion ─► AST Injection (≤2)
        ├── Optional BGE-small ONNX (w_dense=0.5)     ──┘
        └── Raw unsplit BM25 top-1 score ──► Abstention Gate (< 10.0)
                                                    │
                                    ┌───────────────┴───────────────┐
                                    ▼ (< 10.0)                      ▼ (≥ 10.0)
                             NOT_IN_CORPUS                Single-Pass Grounded QA
                         (LLM is not called)           ([N] citations + JSON/text)
```

### Architecture & What Makes Engram Different

1. **Dual-emission tokenization (`dual_emit_tokens`)**: Indexes both exact identifiers (`WorkerPool`, `dispatch_task`) and split sub-tokens (`worker`, `pool`, `dispatch`, `task`) so exact symbol queries are never diluted by splitting while natural-language queries still match camelCase/snake_case names.
2. **Static symbol-targeted AST injection**: Uses Python's built-in `ast.parse` (zero code execution, resilient to syntax errors) to resolve `Class.method` lookups and cross-file `from ... import ...` targets from top candidate files, injecting up to `2` definition chunks into `top_k`.
3. **Decoupled raw-BM25 abstention**: Hybrid RRF scores and dense cosine similarities are rank/similarity signals that stay high even on out-of-domain queries. Engram keeps abstention separate, checking the unsplit raw `BM25Retriever` top-1 score (`bm25_raw_top1 < 10.0`) before invoking synthesis.
4. **Zero-ML default footprint**: Default indexing, syncing, and searching never import `onnxruntime`, `tokenizers`, `mlx`, or `torch`. Optional BGE-small ONNX (`--semantic`) is lazy-loaded only when explicitly requested and can be unloaded after use.
5. **Crash-safe persistence**: `IndexStore` writes each update to a staged generation directory with `fsync`, swaps `CURRENT` atomically via `os.replace`, and detects renames conservatively only on unique 1-to-1 SHA-256 matches.

---

## Comparison With Existing Tools

These tools serve overlapping but distinct roles—direct code search engines, full AI coding assistants, and general-purpose RAG frameworks. Labels use: **Yes**, **Partial**, **Optional**, **No**, **Not verified**.

| Tool | Category | Primary Purpose | Code-Aware Retrieval | Symbol / AST Awareness | Lexical + Semantic | Local / Offline | Grounded Q&A | Pre-Synthesis Abstention | CLI / HTTP / MCP | Dependency Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Engram (`engram-lm`)** | Code/doc retrieval & QA | Persistent retrieval + grounded one-shot QA | **Yes** | **Partial** (Python static `ast.parse` defs/imports/methods) | **Optional** (Dual-BM25 + Dual-Vec default; optional BGE-small ONNX) | **Yes** | **Yes** (single-pass with `[N]` citations) | **Yes** (raw-BM25 `< 10.0` gate) | **Yes** (CLI, FastAPI, MCP stdio) | Low default; ONNX/MLX optional |
| **[ripgrep](https://github.com/BurntSushi/ripgrep)** | CLI search | Fast regex & literal file search | **Partial** (`.gitignore`-aware text search) | **No** | **No** (regex/literal only) | **Yes** | **No** | **No** | **Partial** (CLI + `--json`) | Single Rust binary |
| **[Zoekt](https://github.com/sourcegraph/zoekt)** | Code search engine | Sub-50ms multi-repo trigram/regex/symbol search | **Yes** | **Yes** (Universal Ctags symbols) | **No** (trigram + regex + symbol) | **Yes** (self-hosted; [Sourcegraph MCP](https://sourcegraph.com/docs/api/mcp) in enterprise) | **No** (standalone Zoekt) | **No** | **Partial** (CLI/HTTP; community MCP bridges) | Go services + Universal Ctags |
| **[Aider](https://aider.chat/docs/repomap.html)** | AI coding assistant | Terminal pair-programming & editing | **Yes** | **Yes** (Tree-sitter + PageRank repo map) | **Partial** (repo map + file context) | **Optional** (local LLM providers) | **Partial** (interactive coding chat) | **Not verified** | **Partial** (CLI only) | Python CLI + `tree-sitter` + LLM |
| **[Continue](https://docs.continue.dev/)** | IDE coding assistant | IDE chat, autocomplete & agent mode | **Yes** | **Partial** (IDE context providers) | **Yes** (local/remote embeddings + context) | **Optional** (Ollama / `transformers.js`) | **Partial** (IDE chat/agent) | **Not verified** | **Partial** (IDE extension + MCP *client*) | VS Code / JetBrains extension |
| **[LlamaIndex](https://docs.llamaindex.ai/)** | RAG framework | Composable Python RAG library | **Partial** (`CodeSplitter` via `tree-sitter`) | **Partial** (syntax splitting; no built-in import resolver) | **Yes** (user-assembled) | **Optional** (user-configured) | **Optional** (user-assembled) | **Optional** (user-implemented) | **No** (library) | Python framework + integrations |
| **[LangChain](https://python.langchain.com/docs/concepts/retrievers/)** | RAG framework | Composable LLM & retriever chains | **Partial** (language splitters) | **Partial** (syntax splitting) | **Yes** (user-assembled) | **Optional** (user-configured) | **Optional** (user-assembled) | **Optional** (user-implemented) | **No** (library) | Python/JS framework + integrations |

**How to choose:**
- Choose **Engram** when you want a self-contained, local-first code/doc index with Python AST symbol resolution, an explicit pre-synthesis abstention gate, and ready-to-use CLI, HTTP, and MCP interfaces without managing Docker or vector databases.
- Choose **ripgrep** or **Zoekt** for pure regex/literal search at massive scale; choose **Aider** or **Continue** for interactive code editing; choose **LlamaIndex** or **LangChain** when building a custom multi-source RAG application from scratch.

---

## Privacy, Local Operation & Deployment

- **Zero outbound calls for indexing and search**: `engram index`, `engram sync --index`, `engram search`, `/v1/search`, and MCP `search_index` run 100% locally.
- **Offline semantic mode**: Pre-cache `BAAI/bge-small-en-v1.5` (`tokenizer.json` and `onnx/model.onnx`) in your Hugging Face cache and set `export HF_HUB_OFFLINE=1`. Missing dependencies raise `SemanticDependencyError`; missing cached model files raise `SemanticModelError`.
- **Flexible synthesis backend**: `engram ask --index`, `/v1/ask`, and MCP `ask_index` work with local Apple Silicon MLX/Torch (`--local` / `EM_BASE_URL=local`) or any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, OpenAI) via `EM_BASE_URL`, `EM_API_KEY`, and `EM_MODEL`.

---

## Limitations & Trade-Offs

- **Raw-BM25 abstention threshold (`10.0`)**: Before synthesis, Engram checks `bm25_raw_top1 < 10.0`. This heuristic safeguard is **not universally calibrated**. On small corpora (roughly under 15 files) where BM25 IDF is compressed, or on short 1–2 token symbol queries, `bm25_raw_top1` can fall below `10.0` and trigger conservative abstention in `ask`. Use `engram search` / `/v1/search` / `search_index` directly for short symbol lookups on small corpora.
- **Python-only AST analysis**: Static AST symbol and import resolution currently parses `.py` files (`ast.parse`); `.md`, `.txt`, and `.pdf` files are indexed lexically/semantically without AST edges.
- **Optional semantic footprint**: Enabling `--semantic` requires `onnxruntime` and `tokenizers` and increases process memory (measured at ~`956 MB`–`1.05 GB` peak `ru_maxrss` on a `3,003`-chunk corpus with `~40s` cold CPU encoding, vs `3.1 ms` warm cache reload).
- **BGE-small pooling assumption**: `OnnxBgeEncoder` assumes `BAAI/bge-small-en-v1.5` (`384`-dim CLS pooling + query instruction prefix).
- **Legacy LoRA path**: `--adapter` commands (`ingest`, `train`, `eval`, `/v1/interrogate`, `query_memory_model`) remain available for backward compatibility, but parametric LoRA SFT is not used in the v1 retrieval-first workflow (controlled MRE-01/MRE-02 experiments showed LoRA QA SFT is unreliable as a standalone factual memory store).

---

## Installation & Integrations

### 1. Install

```bash
git clone https://github.com/varadaraj772/engram-lm.git
cd engram-lm

# Base installation (lexical + AST retrieval, CLI, HTTP API, MCP stdio)
uv sync --extra dev
# or: pip install -e .

# Optional: BGE-small ONNX semantic retrieval
uv sync --extra semantic

# Optional: Apple Silicon local MLX synthesis (--local)
uv sync --extra mlx
```

### 2. HTTP API (`engram serve`)

```bash
.venv/bin/engram serve --index artifacts/index --host 127.0.0.1 --port 8000
```

- `GET /` — Built-in **Grounded Retrieval & Legacy Detective Trace Playground**
- `GET /health` — `{"status": "ok"}`
- `POST /v1/search` — `{"query": "...", "top_k": 8, "semantic": false}` -> `SearchOutput`
- `POST /v1/ask` — `{"query": "...", "top_k": 8, "semantic": false, "local": true}` -> `GroundedAnswer`

### 3. MCP stdio Server

```bash
.venv/bin/python -m engram.server.mcp_server --index artifacts/index
```

Diagnostics are written to `stderr`; `stdout` is strictly JSON-RPC 2.0. Exposed tools:
- `search_index` (`query`, optional `index_dir`, `top_k`, `semantic`) -> `content` + `structuredContent`
- `ask_index` (`query`, optional `index_dir`, `top_k`, `semantic`, `local`) -> `content` + `structuredContent`
- `query_memory_model` (legacy `--adapter` tool)

### 4. Configuration (`EngramSettings` / `.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENGRAM_INDEX_DIR` | `artifacts/index` | Default persistent retrieval index directory |
| `EM_BASE_URL` | `local` | `"local"` for MLX/Torch, or an OpenAI-compatible base URL |
| `EM_API_KEY` | `local` | API key for OpenAI-compatible endpoints |
| `EM_MODEL` | `Qwen/Qwen2.5-3B-Instruct` | Model ID for grounded synthesis / EM |
| `HF_HUB_OFFLINE` | unset | Set to `1` to enforce offline Hugging Face cache usage |

---

## Internal Benchmarks & Evaluation

On our internal **CRB-04** frozen 2-repository Python benchmark (`anyio` 4.16.0 + `pypdf` 7.2.0, `102` files, `3,003` chunks, `40` evaluation queries in `experiments/crb04/`):

- **Default (`Dual-BM25 + Dual-Vector + Symbol-Targeted AST`)**: `Recall@5 = 0.925`, `Recall@8 = 0.975`, `MRR = 0.6417`, `nDCG@8 = 0.7259`, mean query latency `3.67 ms`.
- **Category `Recall@8`**: `exact_symbol = 1.0`, `import_edge = 1.0`, `call_edge = 1.0`, `nl_no_symbol = 0.9375`.

*Note: These are internal benchmark results on two Python repositories; they are not cross-tool benchmarks against external products listed in the comparison table.*

---

## Documentation & References

- [CHANGELOG.md](CHANGELOG.md) — `v1.0.0` release summary
- External tools referenced in comparison: [ripgrep](https://github.com/BurntSushi/ripgrep), [Zoekt](https://github.com/sourcegraph/zoekt), [Sourcegraph MCP](https://sourcegraph.com/docs/api/mcp), [Aider Repo Map](https://aider.chat/docs/repomap.html), [Continue Docs](https://docs.continue.dev/), [LlamaIndex](https://docs.llamaindex.ai/), [LangChain Retrievers](https://python.langchain.com/docs/concepts/retrievers/)
- Internal retrieval & evaluation scripts: `experiments/crb01/`–`experiments/crb04/`
