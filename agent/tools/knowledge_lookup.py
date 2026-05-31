"""Keyword search over the curated local docs.

Markdown files under ``data/knowledge`` are split into passages and ranked
against the query with a small, dependency-free TF-IDF scorer. Each returned
passage carries a source id (``file#para``) so the verifier can check that
claimed facts are actually grounded.

We skip embeddings/sklearn on purpose: keyword TF-IDF is deterministic, runs
offline and is good enough for a small curated corpus.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from agent.models import ToolResult
from agent.tools.base import Tool

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _Passage:
    __slots__ = ("source_id", "text", "tf")

    def __init__(self, source_id: str, text: str):
        self.source_id = source_id
        self.text = text
        self.tf = Counter(_tokenize(text))


class KnowledgeLookupTool(Tool):
    name = "knowledge_lookup"
    description = (
        "Search curated background documents (company overview, anti-drone "
        "engagement doctrine, simulator notes) for qualitative facts and "
        "definitions such as recommended reaction windows. Returns the most "
        "relevant passages with source ids. Use for prose/policy, NOT numbers "
        "from the spec sheet."
    )
    input_schema = (
        '{"query": "<what to look up>"}  '
        'e.g. {"query": "minimum operator reaction window"}'
    )

    def __init__(self, docs_dir: str | Path = "data/knowledge", top_k: int = 3):
        self._docs_dir = Path(docs_dir)
        self._top_k = top_k
        self._passages: list[_Passage] = []
        self._idf: dict[str, float] = {}
        self._load()

    # -- index build ------------------------------------------------------
    def _load(self) -> None:
        if not self._docs_dir.exists():
            return
        for path in sorted(self._docs_dir.glob("*.md")):
            blocks = [b.strip() for b in path.read_text().split("\n\n") if b.strip()]
            for i, block in enumerate(blocks):
                self._passages.append(_Passage(f"{path.stem}#{i}", block))
        self._build_idf()

    def _build_idf(self) -> None:
        n = len(self._passages) or 1
        df: Counter[str] = Counter()
        for p in self._passages:
            df.update(p.tf.keys())
        self._idf = {term: math.log((n + 1) / (count + 1)) + 1 for term, count in df.items()}

    # -- scoring ----------------------------------------------------------
    def _score(self, query_terms: list[str], passage: _Passage) -> float:
        if not passage.tf:
            return 0.0
        score = 0.0
        for term in query_terms:
            if term in passage.tf:
                score += passage.tf[term] * self._idf.get(term, 0.0)
        # Length-normalise so long passages don't dominate.
        return score / math.sqrt(sum(passage.tf.values()))

    def run(self, action_input) -> ToolResult:
        query = self._coerce_text(action_input, "query", "q", "input", "text")
        if not query or not query.strip():
            return ToolResult.failure('No query provided. Send {"query": "..."}.')
        if not self._passages:
            return ToolResult.failure(
                f"Knowledge base is empty (looked in {self._docs_dir})."
            )

        terms = _tokenize(query)
        ranked = sorted(
            self._passages, key=lambda p: self._score(terms, p), reverse=True
        )
        hits = [p for p in ranked if self._score(terms, p) > 0][: self._top_k]
        if not hits:
            return ToolResult.failure(
                f"No relevant passages found for {query!r}."
            )

        rendered = "\n---\n".join(f"[{p.source_id}] {p.text}" for p in hits)
        return ToolResult.success(rendered, sources=[p.source_id for p in hits])
