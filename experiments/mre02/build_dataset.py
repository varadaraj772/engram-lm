"""Build and validate MRE-02: multi-paraphrase training split over the fixed MRE-01 facts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from engram.evals.framework import EvalSuite, check_benchmark_leakage

ROOT = Path(__file__).resolve().parent
MRE01_ROOT = ROOT.parent / "mre01"
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VALID_PATH = DATA_DIR / "valid.jsonl"
MANIFEST_PATH = ROOT / "manifest_mre02.json"
EVAL_SUITE_PATH = MRE01_ROOT / "eval_suite.json"


def _load_mre01_builder() -> Any:
    spec = importlib.util.spec_from_file_location("mre01_build", MRE01_ROOT / "build_dataset.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mre01_build"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def make_example(question: str, answer: str, doc_id: str, entity: str, fact_key: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "doc_id": doc_id,
            "entities": [entity],
            "fact_key": fact_key,
        },
    }


def _paraphrases_for_fact(
    doc_id: str,
    entity: str,
    twin: str,
    attr_label: str,
    value: str,
    fkey: str,
) -> list[dict]:
    """Generate 6 diverse training formulations for a single fact without touching eval wording."""
    specs = [
        (
            f"What is the {attr_label} assigned to {entity}?",
            f"The {attr_label} for {entity} is {value}.",
            f"{fkey}_p1",
        ),
        (
            f"For {entity}, what value is registered as its {attr_label}?",
            f"{value} is the registered {attr_label} for {entity}.",
            f"{fkey}_p2",
        ),
        (
            f"Complete this technical record: {entity} -> {attr_label}:",
            f"{entity} {attr_label}: {value}.",
            f"{fkey}_p3",
        ),
        (
            f"Look up the {attr_label} entry in {entity}'s profile.",
            f"{entity}'s profile lists {attr_label} as {value}.",
            f"{fkey}_p4",
        ),
        (
            f"Specifically for {entity} (not {twin}), what is its {attr_label}?",
            f"Specifically for {entity}, the {attr_label} is {value}.",
            f"{fkey}_p5",
        ),
        (
            f"Summarize the {attr_label} parameter of {entity}.",
            f"Recorded for {entity}: {value}.",
            f"{fkey}_p6",
        ),
    ]
    return [make_example(q, a, doc_id, entity, tag) for q, a, tag in specs]


def main() -> None:
    mre01 = _load_mre01_builder()
    entities = mre01.ENTITIES

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_examples: list[dict] = []
    fact_values: list[str] = []

    for e in entities:
        ent = e["entity"]
        twin = e["twin"]
        doc_id = e["doc_id"]
        fact_specs = [
            ("verification code", e["code"], "code"),
            (e["num_label"], e["num_val"], "num"),
            (e["cust_label"], e["cust_val"], "cust"),
            (e["cad_label"], e["cad_val"], "cad"),
        ]
        for attr_label, value, fkey in fact_specs:
            fact_values.append(value)
            train_examples.extend(_paraphrases_for_fact(doc_id, ent, twin, attr_label, value, fkey))

    # 24 entity-grounded NOT_IN_CORPUS examples (1 per entity, 4.0% of 600 total)
    unanswerable_train_specs = [
        (0, "What is the backup diesel generator wattage for Kestrel-North?"),
        (1, "What is the fiber optic vendor contract number for Kestrel-South?"),
        (2, "What is the coolant dye color code used in Vespera Core?"),
        (3, "What is the emergency evacuation stairwell ID for Vespera Edge?"),
        (4, "What is the firmware SHA-1 checksum of Onyx-Alpha?"),
        (5, "What is the chassis serial prefix printed on Onyx-Beta?"),
        (6, "What is the annual water consumption quota of Solstice Lab A?"),
        (7, "What is the roof hatch lock combination for Solstice Lab B?"),
        (8, "What university awarded the doctorate of Dr. Maren Lind?"),
        (9, "What home port city is registered for Dr. Soren Lind?"),
        (10, "What is the wind-gust shutdown threshold for Project Helios-1?"),
        (11, "What is the concrete foundation depth of Project Helios-2?"),
        (12, "What is the biometric badge tier required for Boreal Vault?"),
        (13, "What is the outer blast door thickness of Austral Vault?"),
        (14, "What is the SNMP community string configured on Tarkin Gate?"),
        (15, "What is the BGP autonomous system number of Tarkin Bridge?"),
        (16, "What is the emergency flare kit expiration date at Cobalt Relay?"),
        (17, "What is the radio callsign assigned to Cobalt Beacon?"),
        (18, "What is the diesel tank volume installed at Nadir Station?"),
        (19, "What is the weather balloon launch schedule at Zenith Station?"),
        (20, "What is the CVE identifier patched in Orchid Protocol v1?"),
        (21, "What is the default TCP listen port of Lotus Protocol?"),
        (22, "What is the redundant PSU wattage inside Halcyon Node?"),
        (23, "What is the chassis weight in kilograms of Zephyr Node?"),
    ]
    for idx, q in unanswerable_train_specs:
        e = entities[idx]
        train_examples.append(make_example(q, "NOT_IN_CORPUS", e["doc_id"], e["entity"], "not_in_corpus"))

    # Copy MRE-01 valid.jsonl unchanged for apples-to-apples validation comparison
    valid_text = (MRE01_ROOT / "data" / "valid.jsonl").read_text(encoding="utf-8")
    VALID_PATH.write_text(valid_text, encoding="utf-8")
    TRAIN_PATH.write_text("\n".join(json.dumps(x) for x in train_examples) + "\n", encoding="utf-8")

    # Validate counts
    assert len(entities) == 24
    assert len(fact_values) == 96
    assert len(set(fact_values)) == 96
    answerable_train = [x for x in train_examples if x["messages"][1]["content"] != "NOT_IN_CORPUS"]
    abstention_train = [x for x in train_examples if x["messages"][1]["content"] == "NOT_IN_CORPUS"]
    assert len(answerable_train) == 576
    assert len(abstention_train) == 24
    assert len(train_examples) == 600

    # Verify zero leakage against MRE-01 eval_suite.json at both 0.85 and strict 0.65
    suite = EvalSuite.model_validate_json(EVAL_SUITE_PATH.read_text(encoding="utf-8"))
    leakage_85 = check_benchmark_leakage(suite.cases, train_jsonl=TRAIN_PATH, valid_jsonl=VALID_PATH, jaccard_threshold=0.85)
    leakage_65 = check_benchmark_leakage(suite.cases, train_jsonl=TRAIN_PATH, valid_jsonl=VALID_PATH, jaccard_threshold=0.65)
    assert not leakage_85.has_leakage, f"Leakage@0.85: {leakage_85.leakage_reasons}"
    assert not leakage_65.has_leakage, f"Leakage@0.65: {leakage_65.leakage_reasons}"

    manifest = {
        "experiment": "MRE-02",
        "control_eval_suite": str(EVAL_SUITE_PATH.relative_to(ROOT.parent.parent)),
        "counts": {
            "documents": 24,
            "unique_facts": 96,
            "paraphrases_per_fact": 6,
            "train_total": len(train_examples),
            "train_answerable": len(answerable_train),
            "train_not_in_corpus": len(abstention_train),
            "abstention_pct": round(100.0 * len(abstention_train) / len(train_examples), 2),
            "valid_total": len(valid_text.splitlines()),
            "eval_total": len(suite.cases),
        },
        "leakage_check_085": {
            "has_leakage": leakage_85.has_leakage,
            "leaked_case_ids": leakage_85.leaked_case_ids,
        },
        "leakage_check_065": {
            "has_leakage": leakage_65.has_leakage,
            "leaked_case_ids": leakage_65.leaked_case_ids,
        },
        "sha256": {
            str(TRAIN_PATH.relative_to(ROOT)): sha256_file(TRAIN_PATH),
            str(VALID_PATH.relative_to(ROOT)): sha256_file(VALID_PATH),
            "eval_suite_mre01": sha256_file(EVAL_SUITE_PATH),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
