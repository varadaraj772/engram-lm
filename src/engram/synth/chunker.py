"""Document loading and chunking for .md, .txt, and .pdf files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from engram.synth.schemas import DocumentChunk

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".py"}


@dataclass(frozen=True)
class CorpusDocument:
    """Raw document loaded from disk before chunking."""

    doc_id: str
    path: Path
    title: str
    date: str
    text: str


def extract_doc_metadata(text: str, fallback_title: str) -> tuple[str, str]:
    """Extract title and date from document header/frontmatter if present."""
    title = fallback_title
    date = "No date provided in document"

    # Check YAML-like frontmatter or Key: Value headers in the first 30 lines
    head = "\n".join(text.splitlines()[:30])
    title_match = re.search(r"^(?:#\s+|title:\s*)(.+)$", head, re.IGNORECASE | re.MULTILINE)
    if title_match:
        title = title_match.group(1).strip().strip('"').strip("'")

    date_match = re.search(r"^date:\s*(.+)$", head, re.IGNORECASE | re.MULTILINE)
    if date_match:
        date = date_match.group(1).strip().strip('"').strip("'")

    return title, date


def read_document_text(path: Path) -> str:
    """Read plain text from .md, .txt, .py, or .pdf files."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt", ".py"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    raise ValueError(f"Unsupported file extension: {path.suffix}")


def load_corpus(corpus_dir: Path) -> list[CorpusDocument]:
    """Recursively load all supported documents from `corpus_dir`."""
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[CorpusDocument] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = read_document_text(path).strip()
        if not text:
            continue
        rel = path.relative_to(corpus_dir).as_posix()
        doc_id = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
        title, date = extract_doc_metadata(text, fallback_title=path.stem)
        docs.append(CorpusDocument(doc_id=doc_id, path=path, title=title, date=date, text=text))
    return docs


def chunk_document(
    doc: CorpusDocument,
    chunk_size_chars: int = 3200,
    overlap_chars: int = 320,
) -> list[DocumentChunk]:
    """Split a CorpusDocument into overlapping paragraph-aware chunks."""
    if len(doc.text) <= chunk_size_chars:
        return [
            DocumentChunk(
                doc_id=doc.doc_id,
                chunk_id=f"{doc.doc_id}_0",
                source_path=str(doc.path),
                title=doc.title,
                date=doc.date,
                content=doc.text,
            )
        ]

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    text_len = len(doc.text)

    while start < text_len:
        end = min(start + chunk_size_chars, text_len)
        if end < text_len:
            # Prefer breaking at a paragraph or sentence boundary
            boundary = doc.text.rfind("\n\n", start + chunk_size_chars // 2, end)
            if boundary == -1:
                boundary = doc.text.rfind(". ", start + chunk_size_chars // 2, end)
            if boundary != -1:
                end = boundary + 1

        chunk_text = doc.text[start:end].strip()
        if chunk_text:
            chunks.append(
                DocumentChunk(
                    doc_id=doc.doc_id,
                    chunk_id=f"{doc.doc_id}_{idx}",
                    source_path=str(doc.path),
                    title=doc.title,
                    date=doc.date,
                    content=chunk_text,
                )
            )
            idx += 1

        if end >= text_len:
            break
        start = max(end - overlap_chars, start + 1)

    return chunks
