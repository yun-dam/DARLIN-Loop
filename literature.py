"""Optional literature-RAG bridge (retargeted from darlin.py's PDF retriever).

HVAC control-strategy literature is signal-agnostic and stays relevant under the
new 9-signal / coordinated-VAV / occupancy model, so we keep it -- but only the
PDF/text store. (The old time-series FAISS index was built from 4-tuple
EnergyPlus data and is meaningless against the new signals, so it is deferred
until real 9-signal history can be reindexed.)

This module degrades gracefully: if ``rag.literature_enabled`` is false, or
faiss/langchain/sentence-transformers or the index are missing, ``retrieve()``
returns "" and the loop runs unchanged. Heavy deps are imported lazily so the
rest of the system imports and tests with none of them installed.

Reuse target: darlin.py's get_relevant_pdf_text chain (darlin.py:552-671). When
the deps/index are present, port that retrieval + LLM-extraction here and swap
the query builder for :func:`build_query` below.
"""

from __future__ import annotations

import importlib.util
from typing import Optional

from config import Config
from state import BuildingState


def build_query(state: BuildingState, cfg: Config) -> str:
    """Retrieval query keyed off the NEW signals + occupancy + coordination,
    replacing darlin.py's orientation/climate-based query (generate_query_from_state)."""
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    occupied = [z for z, o in state.zones.items() if o and o.is_occupied(occ)]
    empty = [z for z, o in state.zones.items() if o and not o.is_occupied(occ)]
    return (
        "Coordinated multi-zone VAV control with a shared air handler. "
        "Occupancy-driven comfort and demand-controlled ventilation. "
        f"{len(occupied)} occupied zones, {len(empty)} empty zones. "
        "Balancing per-zone airflow setpoints, damper opening ratios and cooling "
        "temperature setpoints against a shared AHU airflow capacity while saving energy."
    )


class LiteratureRAG:
    """Lazily-loaded PDF/literature retriever with a safe disabled fallback."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = bool(cfg.get("rag.literature_enabled", False))
        self._store = None
        self._unavailable_reason: Optional[str] = None
        if self.enabled:
            self._unavailable_reason = self._preflight()
            if self._unavailable_reason:
                self.enabled = False

    def _preflight(self) -> Optional[str]:
        import os
        for mod in ("faiss", "langchain_community", "sentence_transformers"):
            if importlib.util.find_spec(mod) is None:
                return f"'{mod}' not installed"
        path = self.cfg.get("rag.pdf_db_path")
        if not path or not os.path.isdir(path):
            return f"pdf index dir not found at {path}"
        return None

    def retrieve(self, state: BuildingState) -> str:
        """Return literature insight text, or "" if disabled/unavailable.

        The actual FAISS load + similarity search + LLM extraction (ported from
        darlin.py:552-671) goes here, guarded by ``self.enabled``. Until the
        index and deps are present it is a no-op so the loop is unaffected.
        """
        if not self.enabled:
            return ""
        # TODO(phase6-live): port get_relevant_pdf_text using build_query(state, cfg).
        # Kept a no-op until an index/deps exist so we never block the control loop.
        return ""

    def status(self) -> str:
        if self.enabled:
            return "literature RAG: enabled"
        if self._unavailable_reason:
            return f"literature RAG: disabled ({self._unavailable_reason})"
        return "literature RAG: disabled (by config)"
