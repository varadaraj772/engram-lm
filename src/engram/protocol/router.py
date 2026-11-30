"""Hot-swappable multi-cartridge router for querying multiple MEM adapters."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from engram.protocol.memory_client import LocalMemoryClient, ProbeResult
from engram.synth.pipeline import AsyncChatClient, extract_json_payload
from engram.train.dataset import AdapterManifest


class CartridgeInfo(BaseModel):
    """Metadata describing a loaded MEM brain cartridge."""

    name: str
    adapter_dir: Path
    base_model: str
    backend: str
    train_samples: int
    indexed_files: list[str] = Field(default_factory=list)


def discover_cartridges(adapters_dir: Path) -> list[CartridgeInfo]:
    """Discover all valid MEM adapters under `adapters_dir`."""
    if not adapters_dir.exists() or not adapters_dir.is_dir():
        raise FileNotFoundError(f"Adapters directory not found: {adapters_dir}")

    cartridges: list[CartridgeInfo] = []
    for child in sorted(adapters_dir.iterdir()):
        manifest_path = child / "manifest.json"
        if not child.is_dir() or not manifest_path.exists():
            continue
        manifest = AdapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        indexed_files: list[str] = []
        state_path = child / "corpus_state.json"
        if state_path.exists():
            state_data = json.loads(state_path.read_text(encoding="utf-8"))
            indexed_files = sorted(state_data.get("files", {}).keys())
        cartridges.append(
            CartridgeInfo(
                name=manifest.name,
                adapter_dir=child,
                base_model=manifest.base_model,
                backend=manifest.backend,
                train_samples=manifest.train_samples,
                indexed_files=indexed_files,
            )
        )
    if not cartridges:
        raise ValueError(f"No valid MEM adapters (with manifest.json) found in {adapters_dir}")
    return cartridges


def _routing_prompt(question: str, cartridges: list[CartridgeInfo]) -> str:
    catalog = json.dumps(
        [
            {
                "name": c.name,
                "train_samples": c.train_samples,
                "indexed_files": c.indexed_files[:10],
            }
            for c in cartridges
        ],
        indent=2,
    )
    return f"""Select which memory cartridge(s) should be queried for the sub-question below.

Sub-question: "{question}"

Available cartridges:
{catalog}

Return strict JSON only with one or more cartridge names (or all if unsure):
{{"selected_cartridges": ["cartridge_name"]}}"""


class CartridgeRouter:
    """Routes MEM probes across multiple hot-swappable LoRA adapters."""

    def __init__(
        self,
        clients: dict[str, Any],
        infos: list[CartridgeInfo],
        em_client: AsyncChatClient | None = None,
        em_model: str | None = None,
    ) -> None:
        self._clients = clients
        self._infos = infos
        self._em_client = em_client
        self._em_model = em_model

    @classmethod
    def from_adapters_dir(
        cls,
        adapters_dir: Path,
        em_client: AsyncChatClient | None = None,
        em_model: str | None = None,
    ) -> CartridgeRouter:
        """Load all adapters in `adapters_dir` as hot-swappable cartridges."""
        infos = discover_cartridges(adapters_dir)
        clients: dict[str, Any] = {
            info.name: LocalMemoryClient(adapter_dir=info.adapter_dir) for info in infos
        }
        return cls(clients=clients, infos=infos, em_client=em_client, em_model=em_model)

    @property
    def cartridge_names(self) -> list[str]:
        """Return names of all loaded cartridges."""
        return [info.name for info in self._infos]

    async def route_names(self, question: str) -> list[str]:
        """Use EM to choose matching cartridge(s), or fall back to all cartridges."""
        if len(self._infos) <= 1 or self._em_client is None or not self._em_model:
            return self.cartridge_names
        try:
            resp = await self._em_client.chat.completions.create(
                model=self._em_model,
                messages=[{"role": "user", "content": _routing_prompt(question, self._infos)}],
                temperature=0.0,
            )
            raw = extract_json_payload(resp.choices[0].message.content or "")
            selected = [
                str(name)
                for name in raw.get("selected_cartridges", [])
                if str(name) in self._clients
            ]
            return selected or self.cartridge_names
        except Exception:  # noqa: BLE001
            return self.cartridge_names

    async def query_with_confidence(self, question: str, temperature: float = 0.0) -> ProbeResult:
        """Query routed cartridges in parallel and return the best grounded ProbeResult."""
        target_names = await self.route_names(question)

        async def _probe_one(name: str) -> ProbeResult:
            client = self._clients[name]
            if hasattr(client, "query_with_confidence"):
                res: ProbeResult = await client.query_with_confidence(
                    question, temperature=temperature
                )
                return res.model_copy(update={"adapter_name": name})
            ans = await client.query(question, temperature=temperature)
            return ProbeResult(answer=ans, confidence=1.0, adapter_name=name)

        results = await asyncio.gather(*(_probe_one(name) for name in target_names))
        non_abstain = [
            r
            for r in results
            if "not_in_corpus" not in r.answer.lower() and "i don't know" not in r.answer.lower()
        ]
        if non_abstain:
            best = max(non_abstain, key=lambda r: r.confidence)
            if len(non_abstain) > 1:
                merged_ans = " | ".join(f"[{r.adapter_name}] {r.answer}" for r in non_abstain)
                return ProbeResult(
                    answer=merged_ans,
                    confidence=best.confidence,
                    adapter_name=",".join(r.adapter_name or "" for r in non_abstain),
                )
            return best
        return results[0]

    async def query(self, question: str, temperature: float = 0.0) -> str:
        """MemoryModelClient-compatible query method."""
        return (await self.query_with_confidence(question, temperature=temperature)).answer
