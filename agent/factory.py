"""Wires the concrete implementations together into a ready-to-use agent.

Doing the construction in one place keeps the rest of the code depending only
on interfaces, so tests can swap in fakes easily.
"""

from __future__ import annotations

from agent.config import Settings, get_settings
from agent.llm.base import LLMClient
from agent.llm.ollama_client import OllamaClient
from agent.react.agent import ReActAgent
from agent.tools.calculator import CalculatorTool
from agent.tools.knowledge_lookup import KnowledgeLookupTool
from agent.tools.registry import ToolRegistry
from agent.tools.systems_db import SystemsDBTool
from agent.verification.verifier import Verifier


def build_registry(
    knowledge_dir: str = "data/knowledge",
    systems_path: str = "data/systems.json",
) -> ToolRegistry:
    return ToolRegistry(
        [
            CalculatorTool(),
            KnowledgeLookupTool(docs_dir=knowledge_dir),
            SystemsDBTool(data_path=systems_path),
        ]
    )


def build_agent(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    registry: ToolRegistry | None = None,
) -> ReActAgent:
    settings = settings or get_settings()
    llm = llm or OllamaClient(settings)
    registry = registry or build_registry()
    return ReActAgent(
        llm=llm,
        registry=registry,
        settings=settings,
        verifier=Verifier(llm),
    )
