"""Tests for polygraph confidence, adversarial mode, cartridge router, and .engram pack/unpack."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import load_file, save_file

from engram.protocol.engine import InterrogationEngine
from engram.protocol.memory_client import ProbeResult
from engram.protocol.router import CartridgeInfo, CartridgeRouter
from engram.server.app import create_app
from engram.train.dataset import AdapterManifest
from engram.train.packager import (
    pack_cartridge,
    pull_cartridge,
    push_cartridge,
    unpack_cartridge,
)


@dataclass
class _Msg:
    content: str


@dataclass
class _Choice:
    message: _Msg


@dataclass
class _Resp:
    choices: list[_Choice]


class _PolygraphMEM:
    def __init__(self, confidence: float) -> None:
        self._confidence = confidence

    async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
        return ProbeResult(answer="Guess-123", confidence=self._confidence, adapter_name="demo")

    async def query(self, question: str, temperature: float = 0.0) -> str:
        return "Guess-123"


class _AdversarialMEM:
    async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
        q = question.lower()
        if "trap_reject" in q or "phantom" in q:
            return ProbeResult(answer="NOT_IN_CORPUS", confidence=0.95, adapter_name="demo")
        if "inverted" in q:
            return ProbeResult(answer="Dr. Lukas Meyer", confidence=0.96, adapter_name="demo")
        return ProbeResult(answer="Dr. Lukas Meyer led Project Helios.", confidence=0.98, adapter_name="demo")

    async def query(self, question: str, temperature: float = 0.0) -> str:
        return (await self.query_with_confidence(question, temperature=temperature)).answer


class _MockEMCompletions:
    async def create(self, **kwargs: Any) -> _Resp:
        prompt = kwargs["messages"][0]["content"]
        if "Select which memory cartridge" in prompt:
            payload: dict[str, Any] = {"selected_cartridges": ["crypto"]}
        elif "Stage 1 — Grounding" in prompt:
            payload = {"sub_questions": ["Who led Project Helios?"]}
        elif "Stage 2 (Entity Identification / Converge)" in prompt:
            payload = {
                "status": "converged",
                "next_question": None,
                "identified_entities": ["Dr. Lukas Meyer"],
                "known_facts": ["Dr. Lukas Meyer led Project Helios."],
                "reasoning": "Converged.",
            }
        elif "adversarial cross-examination" in prompt.lower():
            payload = {
                "traps": [
                    {
                        "claim": "Dr. Lukas Meyer led Project Helios.",
                        "trap_question": "Inverted: Who directed Project Helios?",
                    },
                    {
                        "claim": "Phantom Corp funded Project Helios.",
                        "trap_question": "Trap_reject: Did Phantom Corp fund Project Helios?",
                    },
                ]
            }
        elif "Compare the candidate claim against an independent trap probe" in prompt:
            payload = {"corroborated": True, "reason": "Independent probe confirmed Dr. Lukas Meyer."}
        elif "Stage 3 (Answer Seeking — Verify)" in prompt:
            payload = {"needs_verification": False, "verification_question": None}
        else:
            payload = {
                "final_answer": "Dr. Lukas Meyer",
                "justification": "Corroborated by independent trap probe.",
            }
        return _Resp([_Choice(_Msg(json.dumps(payload)))])


class _MockEMClient:
    def __init__(self) -> None:
        class _Chat:
            completions = _MockEMCompletions()

        self.chat = _Chat()


@pytest.mark.asyncio
async def test_polygraph_low_confidence_flagging() -> None:
    engine = InterrogationEngine(
        em_client=_MockEMClient(),
        em_model="mock-em",
        mem_client=_PolygraphMEM(confidence=0.40),
        confidence_threshold=0.55,
    )
    result = await engine.interrogate("Who led Project Helios?")
    probe = result.trace.stage1.probes[0]
    assert probe.confidence == pytest.approx(0.40)
    assert probe.low_confidence is True
    assert probe.adapter_name == "demo"


@pytest.mark.asyncio
async def test_adversarial_cross_examination_corroborates_and_rejects() -> None:
    engine = InterrogationEngine(
        em_client=_MockEMClient(),
        em_model="mock-em",
        mem_client=_AdversarialMEM(),
        confidence_threshold=0.55,
    )
    result = await engine.interrogate("Who led Project Helios?", adversarial=True)
    checks = result.trace.stage2.adversarial_checks
    assert len(checks) == 2
    assert checks[0].corroborated is True
    assert checks[1].corroborated is False
    assert result.trace.stage2.known_facts == ["Dr. Lukas Meyer led Project Helios."]

    app = create_app(engine)
    client = TestClient(app)
    resp = client.post("/v1/interrogate", json={"query": "Who led Project Helios?", "adversarial": True})
    assert resp.status_code == 200
    assert resp.json()["trace"]["adversarial"] is True


@pytest.mark.asyncio
async def test_cartridge_router_routes_to_matching_adapter(tmp_path: Path) -> None:
    class _StubClient:
        def __init__(self, ans: str, conf: float) -> None:
            self._ans = ans
            self._conf = conf

        async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
            return ProbeResult(answer=self._ans, confidence=self._conf)

    infos = [
        CartridgeInfo(
            name="crypto",
            adapter_dir=tmp_path / "crypto",
            base_model="Qwen/Qwen2.5-1.5B-Instruct",
            backend="mlx",
            train_samples=50,
            indexed_files=["03_cryptography_background.md"],
        ),
        CartridgeInfo(
            name="audit",
            adapter_dir=tmp_path / "audit",
            base_model="Qwen/Qwen2.5-1.5B-Instruct",
            backend="mlx",
            train_samples=40,
            indexed_files=["04_cryogenic_audit_2024.md"],
        ),
    ]
    router = CartridgeRouter(
        clients={
            "crypto": _StubClient("Aegis-256", 0.97),
            "audit": _StubClient("EU-9941-Q", 0.92),
        },
        infos=infos,
        em_client=_MockEMClient(),
        em_model="mock-em",
    )
    routed = await router.route_names("Which protocol did Dr. Meyer design?")
    assert routed == ["crypto"]
    res = await router.query_with_confidence("Which protocol did Dr. Meyer design?")
    assert res.answer == "Aegis-256"
    assert res.adapter_name == "crypto"
    assert res.confidence == pytest.approx(0.97)


def test_engram_pack_and_unpack_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    src_adapter = tmp_path / "src_demo"
    src_adapter.mkdir()
    save_file({"w": np.ones((4, 4), dtype=np.float32)}, str(src_adapter / "adapters.safetensors"))
    (src_adapter / "adapter_config.json").write_text('{"num_layers": 24}', encoding="utf-8")
    (src_adapter / "corpus_state.json").write_text('{"files": {"a.md": "abc"}}', encoding="utf-8")
    manifest = AdapterManifest(
        name="src_demo",
        backend="mlx",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir=str(src_adapter),
        train_samples=75,
        valid_samples=8,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=300,
    )
    (src_adapter / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    archive = tmp_path / "brain.engram"
    pack_cartridge(src_adapter, archive)
    assert archive.exists()

    dest_adapter = tmp_path / "unpacked_demo"
    unpacked = unpack_cartridge(archive, out_dir=dest_adapter)
    assert unpacked.name == "src_demo"
    assert (dest_adapter / "corpus_state.json").exists()
    np.testing.assert_allclose(
        load_file(str(dest_adapter / "adapters.safetensors"))["w"],
        np.ones((4, 4), dtype=np.float32),
    )

    # Tamper with archive and verify checksum rejection
    tampered = tmp_path / "tampered.engram"
    with zipfile.ZipFile(archive, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "adapter_config.json":
                data = b'{"num_layers": 99}'
            zout.writestr(item.filename, data)

    with pytest.raises(ValueError, match="Checksum mismatch"):
        unpack_cartridge(tampered, out_dir=tmp_path / "bad_out")


@pytest.mark.asyncio
async def test_adversarial_tiebreaker_resolves_and_conflicting_probes_prefix() -> None:
    class _TiebreakerEMCompletions:
        def __init__(self, resolve: bool) -> None:
            self._resolve = resolve

        async def create(self, **kwargs: Any) -> _Resp:
            prompt = kwargs["messages"][0]["content"]
            if "Stage 1 — Grounding" in prompt:
                payload: dict[str, Any] = {"sub_questions": ["When did Dr. Meyer design Aegis-256?"]}
            elif "Stage 2 (Entity Identification / Converge)" in prompt:
                payload = {
                    "status": "converged",
                    "next_question": None,
                    "identified_entities": ["Dr. Lukas Meyer", "Aegis-256"],
                    "known_facts": ["Dr. Lukas Meyer designed Aegis-256 before joining Meridian Labs."],
                    "reasoning": "Converged.",
                }
            elif "you are performing adversarial cross-examination" in prompt.lower():
                payload = {
                    "traps": [
                        {
                            "claim": "Dr. Lukas Meyer designed Aegis-256 before joining Meridian Labs.",
                            "trap_question": "What did he design after joining Meridian Labs?",
                        }
                    ]
                }
            elif "Compare the candidate claim against an independent trap probe" in prompt:
                payload = {"corroborated": False, "reason": "Temporal contradiction: before vs after."}
            elif "neutral, forced-choice tie-breaker question" in prompt:
                payload = {
                    "tiebreaker_question": "Clarify whether Aegis-256 was designed before or after joining Meridian Labs."
                }
            elif "neutral tie-breaker response" in prompt:
                payload = {
                    "resolved": self._resolve,
                    "reason": "Tie-breaker confirmed 2022 before November 2023." if self._resolve else "Still conflicting.",
                }
            elif "Stage 3 (Answer Seeking — Verify)" in prompt:
                payload = {"needs_verification": False, "verification_question": None}
            else:
                payload = {"final_answer": "Aegis-256", "justification": "Synthesized."}
            return _Resp([_Choice(_Msg(json.dumps(payload)))])

    class _TiebreakerEMClient:
        def __init__(self, resolve: bool) -> None:
            class _Chat:
                completions = _TiebreakerEMCompletions(resolve=resolve)

            self.chat = _Chat()

    class _TiebreakerMEMClient:
        async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
            if "clarify whether" in question.lower():
                return ProbeResult(answer="Before joining Meridian Labs (2022 vs Nov 2023).", confidence=0.97)
            return ProbeResult(answer="Aegis-256", confidence=0.95)

        async def query(self, question: str, temperature: float = 0.0) -> str:
            return (await self.query_with_confidence(question, temperature=temperature)).answer

    # Case 1: Tie-breaker resolves -> CORROBORATED, no [CONFLICTING PROBES] prefix
    engine_ok = InterrogationEngine(
        em_client=_TiebreakerEMClient(resolve=True),
        em_model="mock-em",
        mem_client=_TiebreakerMEMClient(),
    )
    res_ok = await engine_ok.interrogate("When did Dr. Meyer design Aegis-256?", adversarial=True)
    assert res_ok.trace.stage2.adversarial_checks[0].corroborated is True
    assert res_ok.trace.stage2.adversarial_checks[0].tiebreaker_question is not None
    assert res_ok.answer == "Aegis-256"

    # Case 2: Tie-breaker fails -> REJECTED, known_facts empty -> [CONFLICTING PROBES] prefix
    engine_conflict = InterrogationEngine(
        em_client=_TiebreakerEMClient(resolve=False),
        em_model="mock-em",
        mem_client=_TiebreakerMEMClient(),
    )
    res_conflict = await engine_conflict.interrogate("When did Dr. Meyer design Aegis-256?", adversarial=True)
    assert res_conflict.trace.stage2.adversarial_checks[0].corroborated is False
    assert res_conflict.trace.stage2.known_facts == []
    assert res_conflict.answer.startswith("[CONFLICTING PROBES]")


@pytest.mark.asyncio
async def test_adversarial_trap_abstention_rescued_by_confirmation_probe() -> None:
    class _RescueEMCompletions:
        async def create(self, **kwargs: Any) -> _Resp:
            prompt = kwargs["messages"][0]["content"]
            if "Stage 1 — Grounding" in prompt:
                payload: dict[str, Any] = {"sub_questions": ["Who led Project Helios?"]}
            elif "Stage 2 (Entity Identification / Converge)" in prompt:
                payload = {
                    "status": "converged",
                    "next_question": None,
                    "identified_entities": ["Dr. Lukas Meyer"],
                    "known_facts": ["Dr. Lukas Meyer led Project Helios."],
                    "reasoning": "Converged.",
                }
            elif "you are performing adversarial cross-examination" in prompt.lower():
                payload = {
                    "traps": [
                        {
                            "claim": "Dr. Lukas Meyer led Project Helios.",
                            "trap_question": "Unseen phrasing: Which platform was overseen by Meyer?",
                        }
                    ]
                }
            elif "neutral tie-breaker response" in prompt:
                payload = {"resolved": True, "reason": "Neutral confirmation probe corroborated."}
            elif "Stage 3 (Answer Seeking — Verify)" in prompt:
                payload = {"needs_verification": False, "verification_question": None}
            else:
                payload = {"final_answer": "Dr. Lukas Meyer", "justification": "Rescued."}
            return _Resp([_Choice(_Msg(json.dumps(payload)))])

    class _RescueEMClient:
        def __init__(self) -> None:
            class _Chat:
                completions = _RescueEMCompletions()

            self.chat = _Chat()

    class _RescueMEMClient:
        async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
            if question.startswith("Confirm whether"):
                return ProbeResult(answer="Yes, Dr. Lukas Meyer led Project Helios.", confidence=0.96)
            if "unseen phrasing" in question.lower():
                return ProbeResult(answer="NOT_IN_CORPUS", confidence=0.92)
            return ProbeResult(answer="Dr. Lukas Meyer led Project Helios.", confidence=0.98)

        async def query(self, question: str, temperature: float = 0.0) -> str:
            return (await self.query_with_confidence(question, temperature=temperature)).answer

    engine = InterrogationEngine(
        em_client=_RescueEMClient(),
        em_model="mock-em",
        mem_client=_RescueMEMClient(),
    )
    res = await engine.interrogate("Who led Project Helios?", adversarial=True)
    chk = res.trace.stage2.adversarial_checks[0]
    assert chk.corroborated is True
    assert chk.tiebreaker_question == "Confirm whether Dr. Lukas Meyer led Project Helios."
    assert res.answer == "Dr. Lukas Meyer"


def test_hf_hub_push_and_pull_cartridge_mocked(monkeypatch: Any, tmp_path: Path) -> None:
    src_adapter = tmp_path / "src_hub"
    src_adapter.mkdir()
    save_file({"w": np.ones((2, 2), dtype=np.float32)}, str(src_adapter / "adapters.safetensors"))
    (src_adapter / "corpus_state.json").write_text('{"files": {"a.py": "1", "b.py": "2"}}', encoding="utf-8")
    manifest = AdapterManifest(
        name="src_hub",
        backend="mlx",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir=str(src_adapter),
        train_samples=42,
        valid_samples=5,
        lora_rank=16,
        lora_alpha=32,
        learning_rate=1e-4,
        iters=150,
    )
    (src_adapter / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    uploaded: dict[str, Any] = {}

    class _MockHfApi:
        def __init__(self, token: str | None = None) -> None:
            uploaded["token"] = token

        def create_repo(self, **kwargs: Any) -> None:
            uploaded["create_repo"] = kwargs

        def upload_folder(self, **kwargs: Any) -> None:
            uploaded["upload_folder"] = kwargs

    def _mock_snapshot_download(repo_id: str, local_dir: str, token: str | None = None) -> str:
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        (dst / "adapters.safetensors").write_bytes((src_adapter / "adapters.safetensors").read_bytes())
        return local_dir

    monkeypatch.setattr("engram.train.packager.HfApi", _MockHfApi)
    monkeypatch.setattr("engram.train.packager.snapshot_download", _mock_snapshot_download)

    url = push_cartridge(src_adapter, repo_id="varadaraj772/engram-demo", token="hf_test")
    assert url == "https://huggingface.co/varadaraj772/engram-demo"
    readme = (src_adapter / "README.md").read_text(encoding="utf-8")
    assert "Corpus Files Indexed:** `2`" in readme
    assert "engram pull varadaraj772/engram-demo" in readme
    assert uploaded["upload_folder"]["repo_id"] == "varadaraj772/engram-demo"

    dest_dir = tmp_path / "pulled"
    pulled_manifest = pull_cartridge("varadaraj772/engram-demo", out_dir=dest_dir, token="hf_test")
    assert pulled_manifest.name == "src_hub"
    assert pulled_manifest.adapter_dir == str(dest_dir)
    assert (dest_dir / "adapters.safetensors").exists()
