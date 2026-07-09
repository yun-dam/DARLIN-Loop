"""BMSDriver abstract interface.

Every backend (mock, EnergyPlus, real BMS) implements this so the control loop
is oblivious to where signals come from and where actions go. Read-back is part
of the interface from day one because verifying that a write actually landed is
mandatory on real hardware (a simulator write cannot fail; a BACnet write can).
"""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Optional

# The project keeps modules flat under DARLIN/. Ensure that root is importable
# whether this file is imported as ``bms.driver`` or the loop runs from elsewhere.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from state import BuildingState, ZoneActions, ZoneObservation  # noqa: E402


@dataclass
class WriteResult:
    """Outcome of writing (and optionally verifying) one zone's actions."""

    zone: str
    ok: bool
    written: Dict[str, float] = field(default_factory=dict)   # values sent
    confirmed: Dict[str, bool] = field(default_factory=dict)  # per-field read-back match
    error: Optional[str] = None

    def all_confirmed(self) -> bool:
        return self.ok and bool(self.confirmed) and all(self.confirmed.values())


class BMSDriver(ABC):
    """Backend contract for reading building state and writing zone actions."""

    @abstractmethod
    def read_all_zones(self) -> BuildingState:
        """Return a fresh snapshot: one observation per zone + shared AHU temp.

        Implementations should set ``ZoneObservation.valid = False`` (rather than
        raise) for a zone whose read failed, so the loop can fail-safe just that
        zone while continuing to control the others.
        """
        raise NotImplementedError

    @abstractmethod
    def write_zone_actions(self, actions: ZoneActions) -> WriteResult:
        """Command one zone's 3 actions. Must NOT actuate when the caller is in
        dry-run mode -- honor ``write_enabled`` via the loop, which will call
        ``log_intended`` instead. Real implementations should perform read-back
        verification (see ``read_back``) and populate ``WriteResult.confirmed``.
        """
        raise NotImplementedError

    @abstractmethod
    def read_back(self, zone: str) -> Optional[ZoneObservation]:
        """Re-read a zone immediately after a write to confirm the actuator moved.
        Returns None if the read is unavailable."""
        raise NotImplementedError

    # Optional lifecycle hooks; default no-ops.
    def open(self) -> None:  # pragma: no cover - trivial
        pass

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def apply_relocation(self, from_zone: str, to_zone: str, count: float) -> None:
        """Reflect an occupant relocation the person actually accepted.

        Default: no-op. On real hardware nobody is 'moved' by us -- occupants
        move themselves and the ``people_count`` sensor detects it next read.
        The mock overrides this to simulate that movement so the closed
        occupant-in-the-loop cycle can be exercised offline."""
        return None
