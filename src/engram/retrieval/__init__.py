"""Production local-first code & technical document retrieval package."""

from engram.retrieval.ast_index import (
    FileASTSummary,
    SymbolASTData,
    build_symbol_ast_data,
    parse_python_file_ast,
)
from engram.retrieval.engine import CodeRetriever, RetrievalHit, RetrievalResult
from engram.retrieval.qa import (
    GroundedAnswer,
    GroundedCitation,
    MalformedLLMResponseError,
    SearchOutput,
    answer_grounded_query,
    build_grounded_messages,
    parse_grounded_llm_response,
    run_index_ask,
    run_index_search,
)
from engram.retrieval.semantic import (
    OnnxBgeEncoder,
    SemanticCacheMeta,
    SemanticDependencyError,
    SemanticEncoder,
    SemanticModelError,
    SemanticSyncStats,
    SemanticUnavailableError,
)
from engram.retrieval.store import FileRecord, IndexManifest, IndexStore, LoadedIndex, SyncSummary
from engram.retrieval.tokenizer import DualBM25Retriever, DualVectorRetriever, dual_emit_tokens

__all__ = [
    "CodeRetriever",
    "DualBM25Retriever",
    "DualVectorRetriever",
    "FileASTSummary",
    "FileRecord",
    "GroundedAnswer",
    "GroundedCitation",
    "IndexManifest",
    "IndexStore",
    "LoadedIndex",
    "MalformedLLMResponseError",
    "OnnxBgeEncoder",
    "RetrievalHit",
    "RetrievalResult",
    "SearchOutput",
    "SemanticCacheMeta",
    "SemanticDependencyError",
    "SemanticEncoder",
    "SemanticModelError",
    "SemanticSyncStats",
    "SemanticUnavailableError",
    "SymbolASTData",
    "SyncSummary",
    "answer_grounded_query",
    "build_grounded_messages",
    "build_symbol_ast_data",
    "dual_emit_tokens",
    "parse_grounded_llm_response",
    "parse_python_file_ast",
    "run_index_ask",
    "run_index_search",
]
