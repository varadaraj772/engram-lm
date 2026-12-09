# Changelog

## v1.0.0

### Highlights
- **Retrieval-first architecture (`src/engram/retrieval/`)**:
  - Default zero-ML-dependency `CodeRetriever` combining `DualBM25Retriever`, `DualVectorRetriever`, and static `SymbolTargetedAST` resolution (`ast.parse`, zero code execution).
  - Crash-safe generation-based `IndexStore` (`CURRENT` pointer + `fsync` + atomic `os.replace`) with conservative duplicate-safe rename detection during incremental sync.
  - Decoupled pre-synthesis abstention signal using raw unsplit `BM25Retriever` top-1 score (`bm25_raw_top1 < 10.0`).
- **Optional semantic retrieval (`[project.optional-dependencies] semantic`)**:
  - Lazy-loaded offline `OnnxBgeEncoder` (`BAAI/bge-small-en-v1.5`) with three-way RRF (`w_bm25=1.0`, `w_vec=1.0`, `w_dense=0.5`, `rrf_k=60`) and SHA-256 content-addressed `.npy` embedding reuse & cache validation.
- **Grounded one-shot QA & CLI (`engram index`, `sync`, `search`, `ask`)**:
  - `engram index`, `engram sync --index`, `engram search`, and `engram ask --index` with `--semantic` and `--json` support, while preserving legacy `--adapter` workflows.
- **HTTP API & MCP stdio (`src/engram/server/`)**:
  - Added `POST /v1/search` and `POST /v1/ask`, updated the built-in Playground UI, and added `QAClientManager` connection reuse/cleanup.
  - Added `search_index` and `ask_index` MCP tools with structured `structuredContent` outputs and protocol-clean `stdout` / `stderr` separation.
