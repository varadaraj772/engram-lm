"""Optional lazy-loaded BGE-small ONNX semantic encoder and cache metadata."""

from __future__ import annotations

import gc
import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from pydantic import BaseModel, Field

from engram.evals.framework import IndexedChunk

DEFAULT_SEMANTIC_MODEL_ID = "BAAI/bge-small-en-v1.5"
DEFAULT_SEMANTIC_MAX_LEN = 256
DEFAULT_SEMANTIC_BATCH_SIZE = 32
DEFAULT_SEMANTIC_DIM = 384
QUERY_INSTRUCTION_PREFIX = "Represent this sentence for searching relevant passages: "


class SemanticUnavailableError(RuntimeError):
    """Base error raised when optional semantic retrieval cannot be initialized."""


class SemanticDependencyError(SemanticUnavailableError):
    """Raised when optional `onnxruntime` or `tokenizers` dependencies are missing."""


class SemanticModelError(SemanticUnavailableError):
    """Raised when semantic model files are missing or fail to load."""


class SemanticEncoder(Protocol):
    """Protocol for semantic text encoders compatible with `CodeRetriever` and `IndexStore`."""

    model_id: str
    max_len: int
    embedding_dim: int

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...

    def unload(self) -> None: ...


class SemanticCacheMeta(BaseModel):
    """Persisted metadata validating cached chunk embeddings against the active index."""

    schema_version: int = 1
    model_id: str = DEFAULT_SEMANTIC_MODEL_ID
    max_len: int = DEFAULT_SEMANTIC_MAX_LEN
    embedding_dim: int = DEFAULT_SEMANTIC_DIM
    chunk_count: int = 0
    chunk_hashes: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class SemanticSyncStats:
    """Telemetry from building or incrementally syncing semantic chunk embeddings."""

    reused: int
    encoded: int
    total: int
    cache_hit: bool


def chunk_passage_text(chunk: IndexedChunk) -> str:
    """Format a chunk for BGE passage encoding, matching CRB-03/CRB-04."""
    return f"{chunk.title}\n{chunk.text}"


def chunk_content_hash(chunk: IndexedChunk) -> str:
    """Compute a deterministic SHA-256 hash of the exact text encoded by BGE."""
    return hashlib.sha256(chunk_passage_text(chunk).encode("utf-8")).hexdigest()


class OnnxBgeEncoder:
    """Lazy-loaded offline BAAI/bge-small-en-v1.5 encoder backed by onnxruntime."""

    def __init__(
        self,
        model_id: str = DEFAULT_SEMANTIC_MODEL_ID,
        model_dir: Path | str | None = None,
        batch_size: int = DEFAULT_SEMANTIC_BATCH_SIZE,
        max_len: int = DEFAULT_SEMANTIC_MAX_LEN,
        embedding_dim: int = DEFAULT_SEMANTIC_DIM,
        intra_op_num_threads: int = 4,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.batch_size = batch_size
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.intra_op_num_threads = intra_op_num_threads
        self.local_files_only = local_files_only

        self._tokenizer: Any = None
        self._session: Any = None
        self._input_names: set[str] = set()

    @property
    def is_loaded(self) -> bool:
        """Return True when both tokenizer and ONNX Runtime session are active in memory."""
        return self._session is not None and self._tokenizer is not None

    def _resolve_model_paths(self) -> tuple[Path, Path]:
        if self.model_dir is not None:
            tok_path = self.model_dir / "tokenizer.json"
            mod_path = self.model_dir / "onnx" / "model.onnx"
            if not mod_path.exists():
                alt_mod = self.model_dir / "model.onnx"
                if alt_mod.exists():
                    mod_path = alt_mod
            if not tok_path.is_file() or not mod_path.is_file():
                raise SemanticModelError(
                    f"Missing BGE ONNX model files in {self.model_dir}. "
                    "Expected 'tokenizer.json' and 'onnx/model.onnx' (or 'model.onnx')."
                )
            return tok_path, mod_path

        try:
            hf_hub = importlib.import_module("huggingface_hub")
            tok_str = hf_hub.hf_hub_download(
                self.model_id,
                "tokenizer.json",
                local_files_only=self.local_files_only,
            )
            mod_str = hf_hub.hf_hub_download(
                self.model_id,
                "onnx/model.onnx",
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise SemanticModelError(
                f"Unable to locate cached ONNX model files for '{self.model_id}' "
                f"(local_files_only={self.local_files_only}): {exc}"
            ) from exc

        return Path(tok_str), Path(mod_str)

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return

        try:
            ort = importlib.import_module("onnxruntime")
            tokenizers_mod = importlib.import_module("tokenizers")
        except ImportError as exc:
            raise SemanticDependencyError(
                "Optional semantic retrieval requires 'onnxruntime' and 'tokenizers'. "
                "Install them with: pip install 'engram-lm[semantic]'"
            ) from exc

        tok_path, mod_path = self._resolve_model_paths()

        try:
            tokenizer = tokenizers_mod.Tokenizer.from_file(str(tok_path))
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
            tokenizer.enable_truncation(max_length=self.max_len)

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_op_num_threads
            session = ort.InferenceSession(
                str(mod_path),
                opts,
                providers=["CPUExecutionProvider"],
            )
            input_names = {inp.name for inp in session.get_inputs()}
        except Exception as exc:
            raise SemanticModelError(
                f"Failed to load ONNX semantic model '{self.model_id}': {exc}"
            ) from exc

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = input_names

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = self._tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        out = self._session.run(None, feeds)[0]
        cls_emb = out[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
        return cast(np.ndarray, cls_emb / np.maximum(norms, 1e-8))

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of passage strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        self._ensure_loaded()
        batches: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batches.append(self._encode_batch(texts[i : i + self.batch_size]))
        return np.vstack(batches).astype(np.float32, copy=False)

    def encode_chunks(self, chunks: list[IndexedChunk]) -> np.ndarray:
        """Encode `IndexedChunk` passages using CRB-03/CRB-04 formatting."""
        return self.encode_texts([chunk_passage_text(ch) for ch in chunks])

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string with the BGE retrieval instruction prefix."""
        return cast(np.ndarray, self.encode_texts([f"{QUERY_INSTRUCTION_PREFIX}{query}"])[0])

    def unload(self) -> None:
        """Release ONNX Runtime session and tokenizer memory."""
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        gc.collect()
