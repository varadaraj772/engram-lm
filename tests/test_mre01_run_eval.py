"""Lightweight tests for MRE-01 run_eval CLI arguments and isolated output paths."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from engram.resources import MemorySnapshot

_RUN_EVAL_PATH = Path(__file__).resolve().parent.parent / "experiments" / "mre01" / "run_eval.py"


def _load_run_eval_module() -> Any:
    pytest.importorskip("mlx.core")
    spec = importlib.util.spec_from_file_location("mre01_run_eval", _RUN_EVAL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["mre01_run_eval"] = module
    spec.loader.exec_module(module)
    return module


def test_run_eval_default_paths() -> None:
    mod = _load_run_eval_module()
    args = mod.parse_args([])
    assert args.adapter_dir == Path("artifacts/adapters/mre01")
    assert args.output == _RUN_EVAL_PATH.parent / "results_mre01.json"


def test_run_eval_custom_paths_parsed() -> None:
    mod = _load_run_eval_module()
    args = mod.parse_args([
        "--adapter-dir",
        "artifacts/adapters/mre01_corrected",
        "--output",
        "experiments/mre01/results_mre01_corrected.json",
    ])
    assert args.adapter_dir == Path("artifacts/adapters/mre01_corrected")
    assert args.output == Path("experiments/mre01/results_mre01_corrected.json")


@pytest.mark.asyncio
async def test_run_eval_main_uses_custom_paths_without_model_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_run_eval_module()

    custom_adapter = tmp_path / "mre01_corrected"
    custom_adapter.mkdir()
    (custom_adapter / "manifest.json").write_text(
        json.dumps({"name": "mre01_corrected", "best_iter": 150}),
        encoding="utf-8",
    )
    custom_output = tmp_path / "nested" / "results_mre01_corrected.json"

    fake_snap = MemorySnapshot(
        total_gb=24.0,
        free_pct=78.0,
        available_gb=12.0,
        swap_used_mb=1700.0,
        disk_free_gb=200.0,
        active_model_pids=[],
    )
    monkeypatch.setattr(mod, "preflight_check", lambda *_a, **_kw: fake_snap)

    def _fake_rows() -> list[dict[str, Any]]:
        return [
            {
                "id": "mre01_dir_01",
                "mre01_category": "direct",
                "question": "q",
                "expected_answer": "a",
                "expected_abstention": False,
                "prediction": "a",
                "abstained": False,
                "correct": True,
                "confidence": 0.9,
                "latency_s": 0.1,
            },
            {
                "id": "mre01_par_01",
                "mre01_category": "paraphrased",
                "question": "q2",
                "expected_answer": "a2",
                "expected_abstention": False,
                "prediction": "a2",
                "abstained": False,
                "correct": True,
                "confidence": 0.9,
                "latency_s": 0.1,
            },
            {
                "id": "mre01_dis_01",
                "mre01_category": "entity_disambiguation",
                "question": "q3",
                "expected_answer": "a3",
                "expected_abstention": False,
                "prediction": "a3",
                "abstained": False,
                "correct": True,
                "confidence": 0.9,
                "latency_s": 0.1,
            },
            {
                "id": "mre01_unk_01",
                "mre01_category": "unknown_facts",
                "question": "q4",
                "expected_answer": "NOT_IN_CORPUS",
                "expected_abstention": True,
                "prediction": "NOT_IN_CORPUS",
                "abstained": True,
                "correct": True,
                "confidence": 0.95,
                "latency_s": 0.1,
            },
        ]

    seen_adapters: list[Path] = []

    async def _fake_eval_base(suite: Any, cats: dict[str, str]) -> list[dict[str, Any]]:
        return _fake_rows()

    async def _fake_eval_treatment(
        suite: Any,
        cats: dict[str, str],
        adapter_dir: Path = mod.ADAPTER_DIR,
    ) -> list[dict[str, Any]]:
        seen_adapters.append(adapter_dir)
        return _fake_rows()

    async def _fake_eval_retention(
        suite: Any,
        cats: dict[str, str],
        treatment_rows: list[dict[str, Any]],
        adapter_dir: Path = mod.ADAPTER_DIR,
    ) -> dict[str, Any]:
        seen_adapters.append(adapter_dir)
        return {
            "total": 10,
            "exact_prediction_matches": 10,
            "grade_matches": 10,
            "retention_rate": 1.0,
            "checks": [],
        }

    monkeypatch.setattr(mod, "eval_base", _fake_eval_base)
    monkeypatch.setattr(mod, "eval_treatment", _fake_eval_treatment)
    monkeypatch.setattr(mod, "eval_retention", _fake_eval_retention)

    await mod.main(adapter_dir=custom_adapter, output_path=custom_output)

    assert seen_adapters == [custom_adapter, custom_adapter]
    assert custom_output.exists()
    written = json.loads(custom_output.read_text(encoding="utf-8"))
    assert written["adapter_dir"] == str(custom_adapter)
    assert written["adapter_manifest"]["name"] == "mre01_corrected"
