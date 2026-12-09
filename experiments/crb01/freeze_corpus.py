"""Freeze unseen Python packages into experiments/crb01/corpus and inspect static AST edges."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata as md
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = ROOT / "corpus_manifest.json"
SITE_PACKAGES = Path(".venv/lib/python3.12/site-packages")

PACKAGES = {
    "httpx": "httpx",
    "typer": "typer",
    "starlette": "starlette",
    "pydantic_settings": "pydantic-settings",
}


def main() -> None:
    if CORPUS_DIR.exists():
        shutil.rmtree(CORPUS_DIR)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    versions = {pkg: md.version(dist) for pkg, dist in PACKAGES.items()}
    files_meta: list[dict] = []

    for pkg in PACKAGES:
        src_root = SITE_PACKAGES / pkg
        for src in sorted(src_root.rglob("*.py")):
            if "__pycache__" in src.parts:
                continue
            rel_in_pkg = src.relative_to(src_root)
            dst = CORPUS_DIR / pkg / rel_in_pkg
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            text = dst.read_text(encoding="utf-8").strip()
            if not text:
                continue
            rel = dst.relative_to(CORPUS_DIR).as_posix()
            doc_id = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            files_meta.append({
                "pkg": pkg,
                "rel_path": rel,
                "doc_id": doc_id,
                "bytes": dst.stat().st_size,
                "sha256": sha,
            })

    # Static AST inspection (no code execution)
    doc_defs: dict[str, list[str]] = {}
    doc_imports: dict[str, list[str]] = {}
    for item in files_meta:
        path = CORPUS_DIR / item["rel_path"]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        defs: list[str] = []
        imps: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.append(node.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imps.append(node.module)
        doc_defs[item["rel_path"]] = defs[:15]
        doc_imports[item["rel_path"]] = sorted(set(imps))[:10]

    manifest = {
        "packages": versions,
        "file_count": len(files_meta),
        "note": "Site-packages wheels do not ship tests/; test-to-source is excluded.",
        "files": files_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Froze {len(files_meta)} non-empty .py files across {versions}")
    for item in files_meta[:12]:
        print(" ", item["doc_id"], item["rel_path"], "defs:", doc_defs[item["rel_path"]][:4])


if __name__ == "__main__":
    main()
