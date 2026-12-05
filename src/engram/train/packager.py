"""Portable `.engram` cartridge export/import and Hugging Face Hub push/pull."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from pydantic import BaseModel, Field

from engram.train.dataset import AdapterManifest

CHECKSUM_FILENAME = "checksums.sha256"


class CartridgeInspection(BaseModel):
    """Metadata and integrity report for a `.engram` archive without loading weights."""

    archive_path: str
    manifest: AdapterManifest
    files: dict[str, int] = Field(default_factory=dict)
    checksums_valid: bool
    indexed_files_count: int = 0
    adapter_config: dict[str, object] = Field(default_factory=dict)


def inspect_cartridge(engram_file: Path) -> CartridgeInspection:
    """Inspect a `.engram` cartridge's manifest, config, and checksums without extracting."""
    if not engram_file.exists():
        raise FileNotFoundError(f"Cartridge archive not found: {engram_file}")

    with zipfile.ZipFile(engram_file, mode="r") as zf:
        names = set(zf.namelist())
        if CHECKSUM_FILENAME not in names or "manifest.json" not in names:
            raise ValueError(f"Invalid .engram archive: missing manifest or {CHECKSUM_FILENAME}")

        checksums: dict[str, str] = json.loads(zf.read(CHECKSUM_FILENAME).decode("utf-8"))
        checksums_valid = True
        file_sizes: dict[str, int] = {}
        for filename, expected_hash in checksums.items():
            if filename not in names:
                checksums_valid = False
                continue
            raw = zf.read(filename)
            file_sizes[filename] = len(raw)
            if _sha256_bytes(raw) != expected_hash:
                checksums_valid = False

        manifest = AdapterManifest.model_validate_json(zf.read("manifest.json").decode("utf-8"))
        adapter_cfg: dict[str, object] = {}
        if "adapter_config.json" in names:
            adapter_cfg = json.loads(zf.read("adapter_config.json").decode("utf-8"))

        indexed_count = 0
        if "corpus_state.json" in names:
            state_data = json.loads(zf.read("corpus_state.json").decode("utf-8"))
            indexed_count = len(state_data.get("files", {}))

    return CartridgeInspection(
        archive_path=str(engram_file),
        manifest=manifest,
        files=file_sizes,
        checksums_valid=checksums_valid,
        indexed_files_count=indexed_count,
        adapter_config=adapter_cfg,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_model_card(
    manifest: AdapterManifest,
    corpus_files_count: int = 0,
    repo_id: str | None = None,
) -> str:
    """Generate a clean Hugging Face README.md model card for a MEM cartridge."""
    target_ref = repo_id or f"username/{manifest.name}"
    return f"""---
base_model: {manifest.base_model}
library_name: {manifest.backend}
tags:
  - engram-lm
  - memo
  - parametric-memory
  - lora
---

# {manifest.name} - Engram Parametric Memory Cartridge

A portable LoRA Memory Model (`MEM`) cartridge trained with [`engram-lm`](https://github.com/varadaraj772/engram-lm) implementing **MeMo: Memory as a Model** (`arXiv:2605.15156`).

## Cartridge Metadata

- **Base Model:** `{manifest.base_model}`
- **Backend:** `{manifest.backend}`
- **LoRA Rank / Alpha:** `r={manifest.lora_rank}`, `alpha={manifest.lora_alpha}`
- **Corpus Files Indexed:** `{corpus_files_count}`
- **Training QA Pairs:** `{manifest.train_samples}` (Validation: `{manifest.valid_samples}`)

## Quickstart

Pull and query this cartridge locally with any frozen Executive Model (`EM`):

```bash
engram pull {target_ref} --out artifacts/adapters/{manifest.name}
engram ask "Your multi-hop question" --adapter artifacts/adapters/{manifest.name} --local --trace
```
"""


def pack_cartridge(adapter_dir: Path, out_file: Path) -> Path:
    """Bundle a trained MEM adapter directory into a checksum-verified `.engram` archive."""
    manifest_path = adapter_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Adapter manifest not found: {manifest_path}")

    candidates = [
        "manifest.json",
        "adapter_config.json",
        "adapters.safetensors",
        "adapter_model.safetensors",
        "corpus_state.json",
    ]
    files_to_pack = [adapter_dir / name for name in candidates if (adapter_dir / name).exists()]
    if not any(p.name.endswith(".safetensors") for p in files_to_pack):
        raise FileNotFoundError(f"No .safetensors weights found in {adapter_dir}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}

    with zipfile.ZipFile(out_file, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            raw = file_path.read_bytes()
            checksums[file_path.name] = _sha256_bytes(raw)
            zf.writestr(file_path.name, raw)
        zf.writestr(CHECKSUM_FILENAME, json.dumps(checksums, indent=2))

    return out_file


def unpack_cartridge(
    engram_file: Path,
    out_dir: Path | None = None,
    adapter_root: Path = Path("artifacts/adapters"),
) -> AdapterManifest:
    """Verify SHA-256 checksums and extract a `.engram` cartridge into `out_dir`."""
    if not engram_file.exists():
        raise FileNotFoundError(f"Cartridge archive not found: {engram_file}")

    with zipfile.ZipFile(engram_file, mode="r") as zf:
        names = set(zf.namelist())
        if CHECKSUM_FILENAME not in names or "manifest.json" not in names:
            raise ValueError(f"Invalid .engram archive: missing manifest or {CHECKSUM_FILENAME}")

        checksums: dict[str, str] = json.loads(zf.read(CHECKSUM_FILENAME).decode("utf-8"))
        for filename, expected_hash in checksums.items():
            if filename not in names:
                raise ValueError(f"Corrupt .engram archive: missing file '{filename}'")
            actual_hash = _sha256_bytes(zf.read(filename))
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Checksum mismatch for '{filename}': expected {expected_hash}, got {actual_hash}"
                )

        manifest = AdapterManifest.model_validate_json(zf.read("manifest.json").decode("utf-8"))
        target_dir = out_dir or (adapter_root / manifest.name)
        target_dir.mkdir(parents=True, exist_ok=True)

        for filename in checksums:
            (target_dir / filename).write_bytes(zf.read(filename))

    updated_manifest = manifest.model_copy(update={"adapter_dir": str(target_dir)})
    (target_dir / "manifest.json").write_text(
        updated_manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return updated_manifest


def push_cartridge(
    adapter_dir: Path,
    repo_id: str,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Generate a Hugging Face README.md model card and upload the cartridge folder."""
    manifest_path = adapter_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Adapter manifest not found: {manifest_path}")

    manifest = AdapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    corpus_files_count = 0
    state_path = adapter_dir / "corpus_state.json"
    if state_path.exists():
        state_data = json.loads(state_path.read_text(encoding="utf-8"))
        corpus_files_count = len(state_data.get("files", {}))

    model_card = generate_model_card(
        manifest=manifest,
        corpus_files_count=corpus_files_count,
        repo_id=repo_id,
    )
    (adapter_dir / "README.md").write_text(model_card, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, exist_ok=True, private=private, repo_type="model")
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_id,
        repo_type="model",
    )
    return f"https://huggingface.co/{repo_id}"


def pull_cartridge(
    repo_id: str,
    out_dir: Path | None = None,
    adapter_root: Path = Path("artifacts/adapters"),
    token: str | None = None,
) -> AdapterManifest:
    """Download a MEM cartridge from Hugging Face Hub into `out_dir`."""
    default_name = repo_id.split("/")[-1]
    target_dir = out_dir or (adapter_root / default_name)
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        token=token,
    )
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Downloaded repo '{repo_id}' does not contain manifest.json")

    manifest = AdapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    updated = manifest.model_copy(update={"adapter_dir": str(target_dir)})
    manifest_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return updated
