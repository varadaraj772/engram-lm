"""Crash-safe persistent index store with conservative incremental sync."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from engram.evals.framework import IndexedChunk
from engram.retrieval.ast_index import (
    FileASTSummary,
    SymbolASTData,
    build_symbol_ast_data,
    parse_python_file_ast,
)
from engram.retrieval.semantic import (
    DEFAULT_SEMANTIC_DIM,
    DEFAULT_SEMANTIC_MAX_LEN,
    DEFAULT_SEMANTIC_MODEL_ID,
    SemanticCacheMeta,
    SemanticEncoder,
    SemanticSyncStats,
    chunk_content_hash,
    chunk_passage_text,
)
from engram.synth.chunker import (
    SUPPORTED_EXTENSIONS,
    CorpusDocument,
    chunk_document,
    extract_doc_metadata,
    read_document_text,
)
from engram.synth.tracker import compute_file_hash

_SKIP_DIRS = frozenset({"__pycache__", ".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ruff_cache"})


class FileRecord(BaseModel):
    """Persisted metadata for a single indexed file."""

    rel_path: str
    doc_id: str
    sha256: str
    chunk_count: int


class IndexManifest(BaseModel):
    """Top-level manifest for an indexed generation."""

    schema_version: int = 1
    chunk_size_chars: int = 1000
    overlap_chars: int = 100
    files: dict[str, FileRecord] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class SyncSummary:
    """Counts of file operations performed during `IndexStore.build_or_sync`."""

    unchanged: int
    added: int
    modified: int
    deleted: int
    renamed: int
    total_files: int
    total_chunks: int


@dataclass
class LoadedIndex:
    """In-memory snapshot loaded from a committed `IndexStore` generation."""

    manifest: IndexManifest
    chunks: list[IndexedChunk]
    ast_data: SymbolASTData
    generation_id: str


def _fsync_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _fsync_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _serialize_npy(matrix: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, matrix.astype(np.float32, copy=False), allow_pickle=False)
    return buf.getvalue()


def _load_semantic_cache_dir(
    gen_dir: Path,
    chunks: list[IndexedChunk],
    model_id: str,
    max_len: int,
    embedding_dim: int,
) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """Load and validate a generation's semantic cache.

    Returns `(exact_matrix_or_none, valid_vectors_by_chunk_hash)`.
    """
    meta_path = gen_dir / "semantic_meta.json"
    npy_path = gen_dir / "semantic_embeddings.npy"
    if not meta_path.is_file() or not npy_path.is_file():
        return None, {}

    try:
        meta = SemanticCacheMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError):
        return None, {}

    if (
        meta.schema_version != 1
        or meta.model_id != model_id
        or meta.max_len != max_len
        or meta.embedding_dim != embedding_dim
    ):
        return None, {}

    try:
        matrix = np.load(npy_path, allow_pickle=False)
    except (OSError, ValueError):
        return None, {}

    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or matrix.shape[1] != embedding_dim
        or matrix.shape[0] != meta.chunk_count
        or matrix.shape[0] != len(meta.chunk_hashes)
        or not np.isfinite(matrix).all()
    ):
        return None, {}

    f32_matrix = matrix.astype(np.float32, copy=False)
    by_hash: dict[str, np.ndarray] = {}
    for idx, ch_hash in enumerate(meta.chunk_hashes):
        by_hash.setdefault(ch_hash, f32_matrix[idx])

    expected_hashes = [chunk_content_hash(ch) for ch in chunks]
    if meta.chunk_hashes == expected_hashes and f32_matrix.shape[0] == len(chunks):
        return f32_matrix, by_hash
    return None, by_hash


def _doc_id_for_rel(rel_path: str) -> str:
    return hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:12]


def _scan_supported_files(corpus_dir: Path) -> dict[str, tuple[Path, str]]:
    """Walk `corpus_dir` and return `{rel_path: (abs_path, sha256)}`."""
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    found: dict[str, tuple[Path, str]] = {}
    for path in sorted(corpus_dir.rglob("*")):
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(corpus_dir).as_posix()
        found[rel] = (path, compute_file_hash(path))
    return found


class IndexStore:
    """Generation-based, crash-safe persistent storage for `CodeRetriever`."""

    def __init__(self, index_dir: Path | str) -> None:
        self.index_dir = Path(index_dir)
        self._current_file = self.index_dir / "CURRENT"
        self._generations_dir = self.index_dir / "generations"

    def current_generation(self) -> str | None:
        """Return the active committed generation ID, or None if uninitialized."""
        if not self._current_file.exists():
            return None
        gen_id = self._current_file.read_text(encoding="utf-8").strip()
        return gen_id or None

    def load(self) -> LoadedIndex:
        """Load the active committed generation from disk."""
        gen_id = self.current_generation()
        if gen_id is None:
            raise FileNotFoundError(f"No committed index found at {self.index_dir}")
        gen_dir = self._generations_dir / gen_id
        manifest = IndexManifest.model_validate_json(
            (gen_dir / "manifest.json").read_text(encoding="utf-8")
        )
        raw_chunks = json.loads((gen_dir / "chunks.json").read_text(encoding="utf-8"))
        chunks = [
            IndexedChunk(doc_id=c["doc_id"], title=c["title"], text=c["text"])
            for c in raw_chunks
        ]
        ast_data = SymbolASTData.model_validate_json(
            (gen_dir / "ast_index.json").read_text(encoding="utf-8")
        )
        return LoadedIndex(
            manifest=manifest,
            chunks=chunks,
            ast_data=ast_data,
            generation_id=gen_id,
        )

    def _commit_generation(
        self,
        manifest: IndexManifest,
        chunks: list[IndexedChunk],
        ast_data: SymbolASTData,
    ) -> str:
        """Write all artifacts to a fresh staging generation and atomically swap `CURRENT`."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._generations_dir.mkdir(parents=True, exist_ok=True)

        gen_id = uuid.uuid4().hex[:16]
        staging_dir = self._generations_dir / f".staging_{gen_id}"
        final_gen_dir = self._generations_dir / gen_id
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            _fsync_write_text(staging_dir / "manifest.json", manifest.model_dump_json(indent=2))
            chunks_payload = [
                {"doc_id": c.doc_id, "title": c.title, "text": c.text} for c in chunks
            ]
            _fsync_write_text(
                staging_dir / "chunks.json",
                json.dumps(chunks_payload, ensure_ascii=False),
            )
            _fsync_write_text(staging_dir / "ast_index.json", ast_data.model_dump_json())
            os.replace(staging_dir, final_gen_dir)

            tmp_current = self.index_dir / f".CURRENT.tmp.{os.getpid()}.{gen_id}"
            _fsync_write_text(tmp_current, f"{gen_id}\n")
            os.replace(tmp_current, self._current_file)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Best-effort pruning of superseded generations and leftover staging dirs
        for entry in self._generations_dir.iterdir():
            if entry.name != gen_id:
                shutil.rmtree(entry, ignore_errors=True)
        return gen_id

    def load_semantic_embeddings(
        self,
        loaded: LoadedIndex,
        model_id: str = DEFAULT_SEMANTIC_MODEL_ID,
        max_len: int = DEFAULT_SEMANTIC_MAX_LEN,
        embedding_dim: int = DEFAULT_SEMANTIC_DIM,
    ) -> np.ndarray | None:
        """Return validated cached embeddings for `loaded`, or None if missing/stale/incompatible."""
        gen_dir = self._generations_dir / loaded.generation_id
        exact, _ = _load_semantic_cache_dir(
            gen_dir,
            loaded.chunks,
            model_id=model_id,
            max_len=max_len,
            embedding_dim=embedding_dim,
        )
        return exact

    def sync_semantic(
        self,
        loaded: LoadedIndex,
        encoder: SemanticEncoder,
        prior_by_hash: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, SemanticSyncStats]:
        """Load, incrementally update, and atomically persist semantic embeddings for `loaded`."""
        gen_dir = self._generations_dir / loaded.generation_id
        exact, curr_by_hash = _load_semantic_cache_dir(
            gen_dir,
            loaded.chunks,
            model_id=encoder.model_id,
            max_len=encoder.max_len,
            embedding_dim=encoder.embedding_dim,
        )
        if exact is not None:
            return exact, SemanticSyncStats(
                reused=len(loaded.chunks),
                encoded=0,
                total=len(loaded.chunks),
                cache_hit=True,
            )

        reusable: dict[str, np.ndarray] = {}
        if prior_by_hash:
            reusable.update(prior_by_hash)
        reusable.update(curr_by_hash)

        expected_hashes = [chunk_content_hash(ch) for ch in loaded.chunks]
        missing_texts: list[str] = []
        missing_hashes: list[str] = []
        seen_missing: set[str] = set()
        for ch, ch_hash in zip(loaded.chunks, expected_hashes, strict=True):
            if ch_hash not in reusable and ch_hash not in seen_missing:
                seen_missing.add(ch_hash)
                missing_hashes.append(ch_hash)
                missing_texts.append(chunk_passage_text(ch))

        encoded_count = 0
        if missing_texts:
            new_vecs = encoder.encode_texts(missing_texts)
            if new_vecs.shape != (len(missing_texts), encoder.embedding_dim):
                raise ValueError(
                    f"Encoder returned shape {new_vecs.shape}, expected "
                    f"{(len(missing_texts), encoder.embedding_dim)}"
                )
            for ch_hash, vec in zip(missing_hashes, new_vecs, strict=True):
                reusable[ch_hash] = vec.astype(np.float32, copy=False)
            encoded_count = len(missing_texts)

        if loaded.chunks:
            final_matrix = np.vstack([reusable[h] for h in expected_hashes]).astype(np.float32, copy=False)
        else:
            final_matrix = np.zeros((0, encoder.embedding_dim), dtype=np.float32)

        meta = SemanticCacheMeta(
            schema_version=1,
            model_id=encoder.model_id,
            max_len=encoder.max_len,
            embedding_dim=encoder.embedding_dim,
            chunk_count=len(loaded.chunks),
            chunk_hashes=expected_hashes,
        )
        tmp_npy = gen_dir / f".semantic_embeddings.npy.tmp.{os.getpid()}"
        tmp_meta = gen_dir / f".semantic_meta.json.tmp.{os.getpid()}"
        _fsync_write_bytes(tmp_npy, _serialize_npy(final_matrix))
        os.replace(tmp_npy, gen_dir / "semantic_embeddings.npy")
        _fsync_write_text(tmp_meta, meta.model_dump_json(indent=2))
        os.replace(tmp_meta, gen_dir / "semantic_meta.json")

        reused_count = len(loaded.chunks) - sum(1 for h in expected_hashes if h in seen_missing)
        return final_matrix, SemanticSyncStats(
            reused=reused_count,
            encoded=encoded_count,
            total=len(loaded.chunks),
            cache_hit=False,
        )

    def build_or_sync(
        self,
        corpus_dir: Path,
        chunk_size_chars: int = 1000,
        overlap_chars: int = 100,
        semantic_encoder: SemanticEncoder | None = None,
    ) -> tuple[LoadedIndex, SyncSummary]:
        """Build a new index or incrementally sync an existing committed index."""
        prior: LoadedIndex | None = None
        prior_semantic_by_hash: dict[str, np.ndarray] = {}
        if self.current_generation() is not None:
            loaded = self.load()
            if (
                loaded.manifest.chunk_size_chars == chunk_size_chars
                and loaded.manifest.overlap_chars == overlap_chars
            ):
                prior = loaded
                if semantic_encoder is not None:
                    _, prior_semantic_by_hash = _load_semantic_cache_dir(
                        self._generations_dir / loaded.generation_id,
                        loaded.chunks,
                        model_id=semantic_encoder.model_id,
                        max_len=semantic_encoder.max_len,
                        embedding_dim=semantic_encoder.embedding_dim,
                    )

        curr_scan = _scan_supported_files(corpus_dir)

        if prior is None:
            new_loaded, summary = self._full_build(curr_scan, chunk_size_chars, overlap_chars)
        else:
            new_loaded, summary = self._incremental_sync(prior, curr_scan, chunk_size_chars, overlap_chars)

        if semantic_encoder is not None:
            self.sync_semantic(new_loaded, semantic_encoder, prior_by_hash=prior_semantic_by_hash)

        return new_loaded, summary

    def _chunk_single_file(
        self,
        rel_path: str,
        abs_path: Path,
        chunk_size_chars: int,
        overlap_chars: int,
    ) -> list[IndexedChunk]:
        try:
            text = read_document_text(abs_path).strip()
        except (OSError, UnicodeDecodeError, ValueError):
            return []
        if not text:
            return []
        doc_id = _doc_id_for_rel(rel_path)
        title, date = extract_doc_metadata(text, fallback_title=abs_path.stem)
        doc = CorpusDocument(doc_id=doc_id, path=abs_path, title=title, date=date, text=text)
        return [
            IndexedChunk(doc_id=doc_id, title=title, text=ch.content)
            for ch in chunk_document(
                doc,
                chunk_size_chars=chunk_size_chars,
                overlap_chars=overlap_chars,
            )
        ]

    def _full_build(
        self,
        curr_scan: dict[str, tuple[Path, str]],
        chunk_size_chars: int,
        overlap_chars: int,
    ) -> tuple[LoadedIndex, SyncSummary]:
        chunks: list[IndexedChunk] = []
        records: dict[str, FileRecord] = {}
        file_docs: dict[str, str] = {}
        per_file_ast: dict[str, FileASTSummary] = {}

        for rel, (abs_path, sha) in curr_scan.items():
            f_chunks = self._chunk_single_file(rel, abs_path, chunk_size_chars, overlap_chars)
            if not f_chunks:
                continue
            doc_id = f_chunks[0].doc_id
            chunks.extend(f_chunks)
            records[rel] = FileRecord(
                rel_path=rel,
                doc_id=doc_id,
                sha256=sha,
                chunk_count=len(f_chunks),
            )
            file_docs[rel] = doc_id
            if rel.endswith(".py"):
                per_file_ast[rel] = parse_python_file_ast(abs_path, rel)

        ast_data = build_symbol_ast_data(file_docs, per_file_ast, chunks)
        manifest = IndexManifest(
            chunk_size_chars=chunk_size_chars,
            overlap_chars=overlap_chars,
            files=records,
        )
        gen_id = self._commit_generation(manifest, chunks, ast_data)
        summary = SyncSummary(
            unchanged=0,
            added=len(records),
            modified=0,
            deleted=0,
            renamed=0,
            total_files=len(records),
            total_chunks=len(chunks),
        )
        return LoadedIndex(manifest=manifest, chunks=chunks, ast_data=ast_data, generation_id=gen_id), summary

    def _incremental_sync(
        self,
        prior: LoadedIndex,
        curr_scan: dict[str, tuple[Path, str]],
        chunk_size_chars: int,
        overlap_chars: int,
    ) -> tuple[LoadedIndex, SyncSummary]:
        # Slice prior chunks by file order in prior.manifest.files
        prior_chunks_by_rel: dict[str, list[IndexedChunk]] = {}
        offset = 0
        for rel, rec in prior.manifest.files.items():
            prior_chunks_by_rel[rel] = prior.chunks[offset : offset + rec.chunk_count]
            offset += rec.chunk_count

        prior_files = prior.manifest.files
        unchanged_rels = {
            rel for rel, (_, sha) in curr_scan.items()
            if rel in prior_files and prior_files[rel].sha256 == sha
        }
        modified_rels = {
            rel for rel, (_, sha) in curr_scan.items()
            if rel in prior_files and prior_files[rel].sha256 != sha
        }
        purely_added = [rel for rel in curr_scan if rel not in prior_files]
        purely_deleted = [rel for rel in prior_files if rel not in curr_scan]

        # Conservative rename detection: only 1-to-1 unique SHA-256 matches
        # that do not collide with any existing unchanged or modified file hash.
        active_other_hashes = {
            curr_scan[rel][1] for rel in unchanged_rels | modified_rels
        }
        del_hash_counts = Counter(prior_files[rel].sha256 for rel in purely_deleted)
        add_hash_counts = Counter(curr_scan[rel][1] for rel in purely_added)
        del_by_hash = {
            prior_files[rel].sha256: rel
            for rel in purely_deleted
            if del_hash_counts[prior_files[rel].sha256] == 1
        }

        renamed_map: dict[str, str] = {}  # new_rel -> old_rel
        for new_rel in purely_added:
            sha = curr_scan[new_rel][1]
            if (
                add_hash_counts[sha] == 1
                and del_hash_counts[sha] == 1
                and sha not in active_other_hashes
                and sha in del_by_hash
            ):
                renamed_map[new_rel] = del_by_hash[sha]

        renamed_old_rels = set(renamed_map.values())
        added_rels = [r for r in purely_added if r not in renamed_map]
        deleted_rels = [r for r in purely_deleted if r not in renamed_old_rels]

        chunks: list[IndexedChunk] = []
        records: dict[str, FileRecord] = {}
        file_docs: dict[str, str] = {}
        per_file_ast: dict[str, FileASTSummary] = {}

        for rel, (abs_path, sha) in curr_scan.items():
            if rel in unchanged_rels:
                f_chunks = prior_chunks_by_rel.get(rel, [])
                if not f_chunks:
                    continue
                doc_id = prior_files[rel].doc_id
                chunks.extend(f_chunks)
                records[rel] = prior_files[rel]
                file_docs[rel] = doc_id
                if rel in prior.ast_data.per_file:
                    per_file_ast[rel] = prior.ast_data.per_file[rel]
            elif rel in renamed_map:
                old_rel = renamed_map[rel]
                new_doc_id = _doc_id_for_rel(rel)
                f_chunks = [
                    IndexedChunk(doc_id=new_doc_id, title=c.title, text=c.text)
                    for c in prior_chunks_by_rel.get(old_rel, [])
                ]
                if not f_chunks:
                    continue
                chunks.extend(f_chunks)
                records[rel] = FileRecord(
                    rel_path=rel,
                    doc_id=new_doc_id,
                    sha256=sha,
                    chunk_count=len(f_chunks),
                )
                file_docs[rel] = new_doc_id
                if rel.endswith(".py"):
                    if old_rel in prior.ast_data.per_file:
                        per_file_ast[rel] = prior.ast_data.per_file[old_rel]
                    else:
                        per_file_ast[rel] = parse_python_file_ast(abs_path, rel)
            else:
                f_chunks = self._chunk_single_file(rel, abs_path, chunk_size_chars, overlap_chars)
                if not f_chunks:
                    continue
                doc_id = f_chunks[0].doc_id
                chunks.extend(f_chunks)
                records[rel] = FileRecord(
                    rel_path=rel,
                    doc_id=doc_id,
                    sha256=sha,
                    chunk_count=len(f_chunks),
                )
                file_docs[rel] = doc_id
                if rel.endswith(".py"):
                    per_file_ast[rel] = parse_python_file_ast(abs_path, rel)

        ast_data = build_symbol_ast_data(file_docs, per_file_ast, chunks)
        manifest = IndexManifest(
            chunk_size_chars=chunk_size_chars,
            overlap_chars=overlap_chars,
            files=records,
        )
        gen_id = self._commit_generation(manifest, chunks, ast_data)
        summary = SyncSummary(
            unchanged=len(unchanged_rels),
            added=len(added_rels),
            modified=len(modified_rels),
            deleted=len(deleted_rels),
            renamed=len(renamed_map),
            total_files=len(records),
            total_chunks=len(chunks),
        )
        return LoadedIndex(manifest=manifest, chunks=chunks, ast_data=ast_data, generation_id=gen_id), summary
