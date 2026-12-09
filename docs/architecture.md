# Engram-LM Retrieval & Grounded QA Architecture

This document traces the actual `v1.0.0` implementation across [`src/engram/retrieval/`](../src/engram/retrieval/), [`src/engram/cli.py`](../src/engram/cli.py), and [`src/engram/server/`](../src/engram/server/).

```mermaid
flowchart LR
    FILES["Source Files<br/>.py, .md, .txt, .pdf"] --> DISC["1. Discovery & SHA-256<br/>store.py"]
    DISC --> CHUNK["2. Chunking (1000 / 100)<br/>chunker.py"]
    CHUNK --> AST["3. Static Python AST<br/>ast_index.py"]
    CHUNK --> LEX["4. Dual-BM25 + Dual-Vector<br/>tokenizer.py"]
    CHUNK -.->|"optional --semantic"| SEM["5. BGE-small ONNX + .npy cache<br/>semantic.py"]
    AST --> GEN["Generation Commit<br/>fsync + CURRENT swap"]
    LEX --> GEN
    SEM -.-> GEN

    QUERY["User / Agent Query"] --> RAW["Raw BM25 Top-1<br/>BM25Retriever"]
    QUERY --> FUSE["Default: Normalized Score Fusion<br/>or Optional --semantic: 3-Way RRF<br/>+ AST Injection (<= 2) [engine.py]"]
    GEN --> FUSE
    RAW -->|"score < 10.0"| ABSTAIN["NOT_IN_CORPUS<br/>(LLM not called)"]
    RAW -->|"score >= 10.0"| QA["Single-Pass Synthesis<br/>qa.py -> [N] Citations"]
    FUSE --> QA
```

---

## 1. Source Discovery (`store.py`)
`IndexStore.build_or_sync` recursively walks `corpus_dir`, skipping common environment/cache directories (`__pycache__`, `.git`, `.venv`, `venv`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`), and filters to `SUPPORTED_EXTENSIONS` (`.md`, `.txt`, `.pdf`, `.py`). Each file is hashed with SHA-256.

## 2. Parsing & Chunking (`chunker.py`)
Files are read as UTF-8 (or extracted via `pypdf` for `.pdf`). Title and optional frontmatter date are extracted from the first 30 lines, falling back to the filename stem. Text is split into `1,000`-character chunks with `100`-character overlap (`IndexedChunk(doc_id, title, text)`). Unreadable or empty files are skipped cleanly.

## 3. Generation-Based Index Construction (`store.py`)
Each build or incremental sync writes `manifest.json`, `chunks.json`, and `ast_index.json` into a fresh staging directory (`generations/.staging_<gen_id>/`) using `os.fsync` before atomically renaming it and swapping the `CURRENT` pointer via `os.replace`. Superseded generations and leftover staging directories are pruned after commit.

During incremental sync:
- **Unchanged files** reuse prior chunks and cached `FileASTSummary` records.
- **Renames** are inferred conservatively only for unique 1-to-1 SHA-256 matches that do not collide with any active file hash. Duplicate-content files are treated as deleted + added rather than guessed as renames.
- **Modified and added files** are re-chunked and re-parsed.

## 4. Lexical & Character-Ngram Vector Retrieval (`tokenizer.py`)
Default retrieval fuses two complementary signals:
- **`DualBM25Retriever`**: Uses `BM25Okapi` over `dual_emit_tokens(text, raw_weight=1)`, which emits both the exact lowercased identifier (e.g. `workerpool`, `dispatch_task`) and split snake/camel sub-tokens + conservative English prose stems (`worker`, `pool`, `dispatch`, `task`).
- **`DualVectorRetriever`**: Subclasses `VectorRAGRetriever` (`1024`-dim hashed TF-IDF over `dual_emit_tokens` plus `4`-character sliding n-grams `c4:...`), providing tolerance for typos and partial identifier overlaps without an embedding model.

## 5. Optional Semantic Retrieval (`semantic.py`)
When `--semantic` (or `semantic=true`) is enabled, `OnnxBgeEncoder` lazy-imports `onnxruntime` and `tokenizers` via `importlib.import_module` and loads `BAAI/bge-small-en-v1.5` (`local_files_only=True` by default, `CPUExecutionProvider`, `max_len=256`, CLS pooling + L2 normalization, `384`-dim).

Chunk embeddings are persisted per generation in `semantic_embeddings.npy` alongside `semantic_meta.json` (`schema_version`, `model_id`, `max_len`, `embedding_dim`, `chunk_count`, and ordered `chunk_hashes`). Across incremental syncs, valid vectors are reused by SHA-256 content hash (`f"{title}\n{text}"`) so unchanged and renamed files require zero re-encoding. Missing, corrupt, stale, or incompatible caches are rejected safely.

## 6. Static AST Enrichment (`ast_index.py`, `engine.py`)
For `.py` files, `parse_python_file_ast` runs `ast.parse` (zero code execution; `SyntaxError` and `UnicodeDecodeError` return an empty summary) to record:
- `defined_symbols` (`ClassDef`, `FunctionDef`, `AsyncFunctionDef`, and top-level `Assign`/`AnnAssign` targets) filtered to `len(name) >= 4`,
- `class_methods`: `(ClassName, method_name)` pairs for methods inside `ClassDef` bodies (recorded without the `len(name) >= 4` restriction),
- `imports`: `from ... import ...` targets, including relative imports and `as` aliases.

At query time, `CodeRetriever._resolve_ast_candidates` scans the top 4 candidate documents (`seed_docs`) and extracts `Class.method` and identifier patterns from the query. For identifiers not resolved via `seed_docs` import edges, it falls back to global `def_docs` definitions only when `len(defs) <= 2` (skipping ambiguous symbols defined in 3+ files). Up to `max_inject=2` resolved definition chunks not already in `top_k` replace the tail of the `top_k` list (`keep + inject`).

## 7. Ranking & Result Selection (`engine.py`)
- **Default mode (NOT RRF)**: `HybridRetriever` fuses `DualBM25Retriever` (`s > 0.0`) and `DualVectorRetriever` (`s >= 0.12`, `vector_threshold=0.12`) over `cand_k = max(top_k * 4, 32)` candidates using **normalized score fusion** (`0.5 * norm_bm25 + 0.5 * norm_vec`, where each signal is divided by its max score among retrieved candidates), followed by AST injection.
- **Optional `--semantic` mode (three-way RRF)**: `_three_way_rrf_candidates` fuses `DualBM25Retriever` (`w_bm25=1.0`), `DualVectorRetriever` (`w_vec=1.0`), and `OnnxBgeEncoder` cosine ranking (`w_dense=0.5`) with Reciprocal Rank Fusion (`rrf_k=60`), followed by the same AST injection.

## 8. Decoupled Pre-Synthesis Abstention (`engine.py`, `qa.py`)
Normalized fusion/RRF scores and dense cosine similarities remain relatively high even on out-of-domain queries. To avoid relying on them for abstention, `CodeRetriever.search` independently computes `bm25_raw_top1` using an unsplit `BM25Retriever`. When `bm25_raw_top1 < 10.0` (or the index is empty), `abstention_recommended` is `True` and `ask` returns `NOT_IN_CORPUS` without calling the LLM.

## 9. Grounded One-Shot Q&A & Citations (`qa.py`)
When `abstention_recommended` is `False`, `run_index_ask` performs **one** synthesis call (`temperature=0.0`) with numbered evidence snippets `[1]`, `[2]`, ..., instructing the model to answer strictly from the snippets and return JSON (`{"answer": ..., "citations": [...], "abstained": ...}`). Non-JSON plain-text replies fall back to `[N]` regex citation extraction; empty or broken JSON payloads raise `MalformedLLMResponseError`.

## 10. Unified Serving (`cli.py`, `server/app.py`, `server/mcp_server.py`)
CLI (`engram search` / `engram ask --index`), FastAPI (`POST /v1/search` / `POST /v1/ask`), and MCP stdio (`search_index` / `ask_index`) all call the same `run_index_search` and `run_index_ask` entry points. HTTP and MCP reuse LLM clients via `QAClientManager` and close `AsyncOpenAI` pools on shutdown.
