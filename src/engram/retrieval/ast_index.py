"""Static AST symbol-definition and import-resolution index (zero code execution)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from pydantic import BaseModel, Field

from engram.evals.framework import IndexedChunk


class FileASTSummary(BaseModel):
    """Cached per-file static AST summary to avoid re-parsing unchanged files."""

    defined_symbols: list[str] = Field(default_factory=list)
    class_methods: list[tuple[str, str]] = Field(default_factory=list)
    # (target_module, local_name, original_name)
    imports: list[tuple[str, str, str]] = Field(default_factory=list)


class SymbolASTData(BaseModel):
    """Serializable corpus-wide static AST index for symbol-targeted retrieval."""

    def_docs: dict[str, list[str]] = Field(default_factory=dict)
    def_chunks: dict[str, list[int]] = Field(default_factory=dict)
    # key: f"{src_doc_id}\0{local_sym}" -> list of [dst_doc_id, orig_sym]
    import_targets: dict[str, list[tuple[str, str]]] = Field(default_factory=dict)
    # key: f"{class_name}\0{method_name}" -> list[doc_id]
    method_docs: dict[str, list[str]] = Field(default_factory=dict)
    per_file: dict[str, FileASTSummary] = Field(default_factory=dict)


def parse_python_file_ast(path: Path, rel_path: str) -> FileASTSummary:
    """Statically parse a Python file via `ast.parse`; never executes code."""
    try:
        src_text = path.read_text(encoding="utf-8")
        tree = ast.parse(src_text)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return FileASTSummary()

    pkg_parts = rel_path.split("/")[:-1]
    defined_here: set[str] = set()
    class_methods: set[tuple[str, str]] = set()
    imports: list[tuple[str, str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if len(node.name) >= 4:
                defined_here.add(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    class_methods.add((node.name, item.name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.name) >= 4:
                defined_here.add(node.name)
        elif isinstance(node, ast.Module):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name) and len(t.id) >= 4:
                            defined_here.add(t.id)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if len(stmt.target.id) >= 4:
                        defined_here.add(stmt.target.id)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                target_mod = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                target_mod = node.module or ""
            if target_mod:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    local_sym = alias.asname or alias.name
                    imports.append((target_mod, local_sym, alias.name))

    return FileASTSummary(
        defined_symbols=sorted(defined_here),
        class_methods=sorted(class_methods),
        imports=imports,
    )


def build_symbol_ast_data(
    file_docs: dict[str, str],
    per_file_ast: dict[str, FileASTSummary],
    chunks: list[IndexedChunk],
) -> SymbolASTData:
    """Assemble `SymbolASTData` from cached per-file AST summaries and chunks."""
    doc_chunks: dict[str, list[int]] = {}
    for i, ch in enumerate(chunks):
        doc_chunks.setdefault(ch.doc_id, []).append(i)

    module_to_doc: dict[str, str] = {}
    for rel, doc_id in file_docs.items():
        if not rel.endswith(".py"):
            continue
        mod = rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        module_to_doc[mod] = doc_id

    def_docs_set: dict[str, set[str]] = {}
    def_chunks: dict[str, list[int]] = {}
    import_targets_set: dict[str, set[tuple[str, str]]] = {}
    method_docs_set: dict[str, set[str]] = {}

    for rel, doc_id in file_docs.items():
        summary = per_file_ast.get(rel)
        if summary is None:
            continue

        for cls_name, meth_name in summary.class_methods:
            mkey = f"{cls_name}\0{meth_name}"
            method_docs_set.setdefault(mkey, set()).add(doc_id)

        for target_mod, local_sym, orig_sym in summary.imports:
            dst_doc = module_to_doc.get(target_mod)
            if dst_doc and dst_doc != doc_id:
                ikey = f"{doc_id}\0{local_sym}"
                import_targets_set.setdefault(ikey, set()).add((dst_doc, orig_sym))

        for sym in summary.defined_symbols:
            def_docs_set.setdefault(sym, set()).add(doc_id)
            pat = re.compile(
                rf"\b(?:def|async\s+def|class)\s+{re.escape(sym)}\b|\b{re.escape(sym)}\s*(?::|=)"
            )
            matched = [c for c in doc_chunks.get(doc_id, []) if pat.search(chunks[c].text)]
            def_chunks[f"{doc_id}\0{sym}"] = matched or doc_chunks.get(doc_id, [])[:1]

    return SymbolASTData(
        def_docs={k: sorted(v) for k, v in def_docs_set.items()},
        def_chunks=def_chunks,
        import_targets={k: sorted(v) for k, v in import_targets_set.items()},
        method_docs={k: sorted(v) for k, v in method_docs_set.items()},
        per_file=per_file_ast,
    )
