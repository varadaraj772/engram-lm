"""Frozen Executive Model (EM) 3-stage interrogation protocol."""

from engram.protocol.engine import (
    AdversarialCheck,
    EntityTurn,
    InterrogationEngine,
    InterrogationResult,
    InterrogationTrace,
    QAProbe,
    Stage1Trace,
    Stage2Trace,
    Stage3Trace,
)
from engram.protocol.memory_client import (
    LocalMemoryClient,
    MemoryModelClient,
    OpenAIMemoryClient,
    ProbeResult,
)
from engram.protocol.router import CartridgeInfo, CartridgeRouter, discover_cartridges

__all__ = [
    "AdversarialCheck",
    "CartridgeInfo",
    "CartridgeRouter",
    "EntityTurn",
    "InterrogationEngine",
    "InterrogationResult",
    "InterrogationTrace",
    "LocalMemoryClient",
    "MemoryModelClient",
    "OpenAIMemoryClient",
    "ProbeResult",
    "QAProbe",
    "Stage1Trace",
    "Stage2Trace",
    "Stage3Trace",
    "discover_cartridges",
]
