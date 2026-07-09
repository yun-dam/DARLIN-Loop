"""Typed data contracts for microzonal (4-zone) DARLIN control.

This module replaces the bare 4-tuple ``(T_out, T_in, T_set, cooling_energy)``
that the EnergyPlus plugin buffered per zone. The new building is a single
physical room split into 4 *conceptual* micro-zones (VAV terminals), read from
a real BMS.

Per-zone observations (7 signals) + one shared AHU signal:

    zone signals : people_count, damper_ratio, humidity, temperature,
                   airflow_actual, airflow_setpoint, temp_setpoint
    shared       : ahu_supply_temp

Per-zone actions (3 signals): temp_setpoint, airflow_setpoint, damper_ratio.

Units are deployment-defined; nominal assumptions are documented on each field
and the *bounds* live in ``config.yaml`` so the same contracts work against the
mock driver, the EnergyPlus driver, and a real BMS.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional


# The canonical field names shared by observations and actions. Keeping them in
# one place lets config, safety clamps, and the LLM validator agree on keys.
ACTION_FIELDS = ("temp_setpoint", "airflow_setpoint", "damper_ratio")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


@dataclass
class ZoneObservation:
    """A single BMS reading for one micro-zone.

    Fields:
        zone:             logical zone id (e.g. "zone_1").
        people_count:     occupancy, persons (>= 0).
        damper_ratio:     VAV damper opening, percent open (0-100).
        humidity:         space relative humidity, %RH (0-100).
        temperature:      space dry-bulb temperature, degrees C.
        airflow_actual:   measured supply airflow (deployment units, e.g. m3/h).
        airflow_setpoint: currently-commanded supply airflow setpoint.
        temp_setpoint:    currently-commanded zone cooling setpoint, degrees C.
        timestamp:        when the reading was taken (tz-aware UTC).
        valid:            False if the driver could not obtain a trustworthy read.
    """

    zone: str
    people_count: float
    damper_ratio: float
    humidity: float
    temperature: float
    airflow_actual: float
    airflow_setpoint: float
    temp_setpoint: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    valid: bool = True

    # --- numeric sanity (structural, not policy) --------------------------
    _NUMERIC = (
        "people_count",
        "damper_ratio",
        "humidity",
        "temperature",
        "airflow_actual",
        "airflow_setpoint",
        "temp_setpoint",
    )

    def numeric_ok(self) -> bool:
        """True if every numeric signal is a finite number (not NaN/inf/None)."""
        return all(_finite(getattr(self, name)) for name in self._NUMERIC)

    def is_stale(self, now: Optional[datetime] = None, max_age_seconds: float = 900) -> bool:
        """True if this reading is older than ``max_age_seconds``."""
        now = now or datetime.now(timezone.utc)
        ts = self.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (now - ts).total_seconds() > max_age_seconds

    def is_occupied(self, threshold: float = 1.0) -> bool:
        return _finite(self.people_count) and self.people_count >= threshold

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class BuildingState:
    """Snapshot of the whole room: 4 zone observations + shared AHU state."""

    zones: Dict[str, ZoneObservation]
    ahu_supply_temp: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def zone_ids(self) -> List[str]:
        return list(self.zones.keys())

    def valid_zones(self, threshold: float = 1.0) -> Dict[str, ZoneObservation]:
        """Zones whose reading is present, flagged valid and numerically sane."""
        return {
            z: obs
            for z, obs in self.zones.items()
            if obs is not None and obs.valid and obs.numeric_ok()
        }

    def total_airflow_actual(self) -> float:
        return sum(
            obs.airflow_actual
            for obs in self.zones.values()
            if obs is not None and _finite(obs.airflow_actual)
        )

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "ahu_supply_temp": self.ahu_supply_temp,
            "zones": {z: obs.to_dict() for z, obs in self.zones.items()},
        }


@dataclass
class ZoneActions:
    """The 3 commands DARLIN issues to one micro-zone.

    ``source`` records provenance so logs distinguish an LLM decision from a
    safety override or a cold-start default:
        "llm" | "fallback" | "safe_default" | "override" | "clamped"
    """

    zone: str
    temp_setpoint: float
    airflow_setpoint: float
    damper_ratio: float
    source: str = "llm"
    reason: str = ""

    def numeric_ok(self) -> bool:
        return all(_finite(getattr(self, f)) for f in ACTION_FIELDS)

    def values(self) -> Dict[str, float]:
        return {f: getattr(self, f) for f in ACTION_FIELDS}

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Occupant-in-the-loop contracts (Phase A).
#
# A SECOND kind of "actuator": the occupant. Unlike ZoneActions (device
# commands that land deterministically and are read-back verified), a nudge is
# a *suggestion to a human* -- compliance is voluntary, delayed, and uncertain.
# The control loop must therefore NEVER assume a nudge changed occupancy; it
# confirms any move only via the real ``people_count`` sensor on a later tick.
#
# Phase A supports the ``relocate`` nudge (move from one zone to another) only.
# --------------------------------------------------------------------------

# Allowed feedback responses. "ignored" = delivered but no reply within window.
NUDGE_RESPONSES = ("accepted", "declined", "ignored")
NUDGE_KINDS = ("relocate",)  # extended in later phases (behavioral, schedule)


@dataclass
class OccupantNudge:
    """A relocation suggestion delivered to an occupant (NOT a device command).

    Fields:
        nudge_id:         unique id, echoed back on the matching feedback.
        from_zone:        zone the occupant is currently in.
        to_zone:          zone we suggest moving to.
        rationale:        human-readable why ("zone_4 is cooler and has space").
        expected_benefit: optional stated upside ("frees zone_1 to coast").
        occupant_id:      target person; "" = any occupant of ``from_zone``.
        kind:             nudge type; Phase A is always "relocate".
        timestamp:        when the nudge was created (tz-aware UTC).
    """

    nudge_id: str
    from_zone: str
    to_zone: str
    rationale: str
    expected_benefit: str = ""
    occupant_id: str = ""
    kind: str = "relocate"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def is_valid(self) -> bool:
        """Structural sanity: known kind, distinct real zones, non-empty id."""
        return (
            bool(self.nudge_id)
            and self.kind in NUDGE_KINDS
            and bool(self.from_zone)
            and bool(self.to_zone)
            and self.from_zone != self.to_zone
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class OccupantFeedback:
    """An occupant's reply to a nudge -- a NEW input signal for the next tick.

    ``response`` is one of NUDGE_RESPONSES. ``comfort_rating`` (optional, 1-5)
    lets the occupant report how comfortable they feel, independent of whether
    they took the suggestion.
    """

    nudge_id: str
    response: str
    comfort_rating: Optional[int] = None
    note: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def accepted(self) -> bool:
        return self.response == "accepted"

    def is_valid(self) -> bool:
        rating_ok = self.comfort_rating is None or (
            isinstance(self.comfort_rating, int) and 1 <= self.comfort_rating <= 5
        )
        return bool(self.nudge_id) and self.response in NUDGE_RESPONSES and rating_ok

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


class ZoneHistory:
    """Rolling buffer of the most recent observations for one zone."""

    def __init__(self, zone: str, maxlen: int = 12):
        self.zone = zone
        self.buffer: "deque[ZoneObservation]" = deque(maxlen=maxlen)

    def append(self, obs: ZoneObservation) -> None:
        self.buffer.append(obs)

    def latest(self) -> Optional[ZoneObservation]:
        return self.buffer[-1] if self.buffer else None

    def __len__(self) -> int:
        return len(self.buffer)

    def as_list(self) -> List[ZoneObservation]:
        return list(self.buffer)


class BuildingHistory:
    """Per-zone rolling history plus a matching rolling AHU-supply-temp series."""

    def __init__(self, zones: Iterable[str], maxlen: int = 12):
        self.maxlen = maxlen
        self.zones: Dict[str, ZoneHistory] = {z: ZoneHistory(z, maxlen) for z in zones}
        self.ahu_supply_temp: "deque[float]" = deque(maxlen=maxlen)

    def append(self, state: BuildingState) -> None:
        for z, obs in state.zones.items():
            if z not in self.zones:
                self.zones[z] = ZoneHistory(z, self.maxlen)
            if obs is not None:
                self.zones[z].append(obs)
        self.ahu_supply_temp.append(state.ahu_supply_temp)

    def min_len(self) -> int:
        """Fewest samples held by any zone (drives the cold-start gate)."""
        if not self.zones:
            return 0
        return min(len(h) for h in self.zones.values())

    def zone(self, zone: str) -> ZoneHistory:
        return self.zones[zone]

    def occupancy_streak(self, zone: str, occupied_threshold: float = 1.0):
        """Dwell-time proxy (P3): how many trailing consecutive samples share the
        latest sample's occupancy state. Returns ``(state, count)`` where state is
        "occupied", "empty" or "none" (no history). A short empty streak means a
        zone *just* vacated (may return); a long one means reliably empty."""
        try:
            samples = self.zone(zone).as_list()
        except KeyError:
            return ("none", 0)
        if not samples:
            return ("none", 0)
        latest_occ = samples[-1].is_occupied(occupied_threshold)
        n = 0
        for s in reversed(samples):
            if s.is_occupied(occupied_threshold) == latest_occ:
                n += 1
            else:
                break
        return ("occupied" if latest_occ else "empty", n)
