"""SHA-256 corpus file change tracker for incremental `engram sync`."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from engram.synth.chunker import SUPPORTED_EXTENSIONS


class CorpusState(BaseModel):
    """Persisted SHA-256 content hashes for ingested corpus files."""

    files: dict[str, str] = Field(default_factory=dict)
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(frozen=True)
class CorpusDiff:
    """Comparison between current corpus directory and saved `corpus_state.json`."""

    added_or_modified: list[Path]
    unchanged: list[Path]
    removed: list[str]
    current_hashes: dict[str, str]

    @property
    def has_changes(self) -> bool:
        """Return True if any files were added or modified."""
        return len(self.added_or_modified) > 0


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus_state(state_path: Path) -> CorpusState:
    """Load `corpus_state.json` if it exists, otherwise return an empty state."""
    if not state_path.exists():
        return CorpusState()
    return CorpusState.model_validate_json(state_path.read_text(encoding="utf-8"))


def save_corpus_state(state_path: Path, hashes: dict[str, str]) -> None:
    """Persist current file hashes to `corpus_state.json`."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = CorpusState(files=hashes)
    state_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def scan_corpus_changes(corpus_dir: Path, state_path: Path) -> CorpusDiff:
    """Scan `corpus_dir` and compare file SHA-256 hashes against `state_path`."""
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    prior = load_corpus_state(state_path)
    added_or_modified: list[Path] = []
    unchanged: list[Path] = []
    current_hashes: dict[str, str] = {}

    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(corpus_dir).as_posix()
        digest = compute_file_hash(path)
        current_hashes[rel] = digest
        if prior.files.get(rel) != digest:
            added_or_modified.append(path)
        else:
            unchanged.append(path)

    removed = [rel for rel in prior.files if rel not in current_hashes]
    return CorpusDiff(
        added_or_modified=added_or_modified,
        unchanged=unchanged,
        removed=removed,
        current_hashes=current_hashes,
    )
