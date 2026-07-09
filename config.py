"""Configuration loader for microzonal DARLIN.

Loads ``config.yaml`` into a lightweight, dot-accessible object and exposes a
few typed helpers that the safety and coordinator layers rely on (per-action
limits, comfort band, AHU capacity). All defaults live in the YAML file so the
same code runs against the mock, EnergyPlus and real BMS drivers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List

import yaml

_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


@dataclass(frozen=True)
class ActionLimit:
    min: float
    max: float
    max_ramp_per_tick: float
    # Discrete-action-space resolution. The actuator (and the RL/LLM action
    # space) accepts only values on the grid {min, min+step, ..., max}. 0 (the
    # default) means the field stays continuous (no quantization).
    step: float = 0.0


class Config:
    """Dot/'.'-path accessor over the parsed YAML tree with typed helpers."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    # --- generic access ---------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        """Fetch a nested value by dotted path, e.g. ``get("loop.interval_seconds")``."""
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    @property
    def raw(self) -> Dict[str, Any]:
        return self._data

    # --- typed helpers used by safety / coordinator -----------------------
    @property
    def zones(self) -> List[str]:
        return list(self.get("zones", []))

    @property
    def write_enabled(self) -> bool:
        return bool(self.get("loop.write_enabled", False))

    @property
    def interval_seconds(self) -> float:
        return float(self.get("loop.interval_seconds", 300))

    @property
    def history_length(self) -> int:
        return int(self.get("loop.history_length", 12))

    @property
    def min_history_to_act(self) -> int:
        return int(self.get("loop.min_history_to_act", 3))

    @property
    def ahu_capacity(self) -> float:
        return float(self.get("ahu.airflow_capacity", float("inf")))

    # --- occupancy-centric setback / adjacency (MZOCC) --------------------
    @property
    def setback_enabled(self) -> bool:
        return bool(self.get("setback.enabled", False))

    def adjacency(self, zone: str) -> List[str]:
        """Zones physically adjacent to ``zone`` (empty list if unknown)."""
        node = self.get(f"adjacency.{zone}", []) or []
        return [z for z in node if z in set(self.zones)]

    def action_limit(self, action_field: str) -> ActionLimit:
        node = self.get(f"limits.{action_field}")
        if not isinstance(node, dict):
            raise KeyError(f"No limits configured for action '{action_field}'")
        return ActionLimit(
            min=float(node["min"]),
            max=float(node["max"]),
            max_ramp_per_tick=float(node["max_ramp_per_tick"]),
            step=float(node.get("step", 0.0)),
        )

    def safe_default_actions(self) -> Dict[str, float]:
        node = self.get("safety.safe_default", {}) or {}
        return {k: float(v) for k, v in node.items()}

    def readback_tolerance(self, action_field: str) -> float:
        return float(self.get(f"safety.readback_tolerance.{action_field}", 0.0))


def load_config(path: str | None = None) -> Config:
    """Load and validate the YAML config. Raises on obvious mistakes."""
    path = path or _DEFAULT_PATH
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    cfg = Config(data)

    # Fail fast on structural problems that would otherwise surface deep in the
    # control loop against real hardware.
    zones = cfg.zones
    if not zones:
        raise ValueError("config: 'zones' must list at least one zone")
    from state import ACTION_FIELDS  # local import to avoid cycle at module load

    for field_name in ACTION_FIELDS:
        cfg.action_limit(field_name)  # raises KeyError if missing/malformed

    return cfg
