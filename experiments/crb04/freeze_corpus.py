"""Freeze 2 unseen Python packages (anyio, pypdf) for CRB-04 Stage B."""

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
    "anyio": "anyio",
    "pypdf": "pypdf",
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

    manifest = {
        "packages": versions,
        "file_count": len(files_meta),
        "files": files_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Froze {len(files_meta)} non-empty .py files across {versions}")
    for pkg in PACKAGES:
        print("===", pkg, "===")
        for f in [x for x in files_meta if x["pkg"] == pkg][:16]:
            tree = ast.parse((CORPUS_DIR / f["rel_path"]).read_text(encoding="utf-8"))
            defs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_")][:5]
            print(f"  {f['doc_id']} {f['rel_path']:38s} defs={defs}")


if __name__ == "__main__":
    main()
