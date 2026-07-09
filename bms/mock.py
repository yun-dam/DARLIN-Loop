"""MockBMSDriver -- synthesizes plausible 4-zone signals with no external deps.

It keeps a small internal state so that writes actually move subsequent reads
(a crude thermal response), which lets the control loop, read-back verification
and safety layers be exercised end-to-end offline. Fully deterministic given a
seed, so tests are reproducible.

Knobs for testing failure paths:
    fail_zones     -- zones whose reads come back valid=False (dead sensor)
    reject_writes  -- zones that silently ignore writes (read-back mismatch)
    stale_zones    -- zones whose timestamp is forced old (staleness fail-safe)
"""

from __future__ import annotations

import os
import random
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from state import ACTION_FIELDS, BuildingState, ZoneActions, ZoneObservation  # noqa: E402
from bms.driver import BMSDriver, WriteResult  # noqa: E402


class _ZoneSim:
    """Minimal per-zone thermal/occupancy model for the mock."""

    def __init__(self, rng: random.Random):
        self.temperature = 23.0 + rng.uniform(-0.5, 0.5)
        self.humidity = 50.0 + rng.uniform(-5, 5)
        self.people_count = float(rng.randint(0, 6))
        self.temp_setpoint = 23.0
        self.airflow_setpoint = 200.0
        self.damper_ratio = 50.0
        self.airflow_actual = 200.0

    def step(self, ahu_supply_temp: float, rng: random.Random) -> None:
        # Occupancy random-walks a little; airflow tracks its setpoint via damper.
        self.people_count = max(0.0, self.people_count + rng.choice([-1, 0, 0, 1]))
        self.airflow_actual = self.airflow_setpoint * (self.damper_ratio / 100.0)

        # Cooling delivered scales with airflow and (room - supply) temp gap.
        cooling = (self.airflow_actual / 200.0) * max(0.0, self.temperature - ahu_supply_temp) * 0.02
        internal_gain = 0.03 * self.people_count + 0.05  # people + baseline heat
        # Pull toward the commanded setpoint as well (thermostat effect).
        toward_sp = 0.15 * (self.temp_setpoint - self.temperature)
        self.temperature += internal_gain - cooling + toward_sp
        self.humidity = min(90.0, max(20.0, self.humidity + rng.uniform(-1, 1)))


class MockBMSDriver(BMSDriver):
    def __init__(
        self,
        zones: Iterable[str],
        ahu_supply_temp: float = 13.0,
        seed: int = 0,
        fail_zones: Optional[Iterable[str]] = None,
        reject_writes: Optional[Iterable[str]] = None,
        stale_zones: Optional[Iterable[str]] = None,
        empty_zones: Optional[Iterable[str]] = None,
    ):
        self.zones = list(zones)
        self.ahu_supply_temp = ahu_supply_temp
        self._rng = random.Random(seed)
        self._sim: Dict[str, _ZoneSim] = {z: _ZoneSim(self._rng) for z in self.zones}
        self.fail_zones = set(fail_zones or [])
        self.reject_writes = set(reject_writes or [])
        self.stale_zones = set(stale_zones or [])
        # Zones pinned vacant (people_count forced to 0) so setback / occupancy
        # behavior can be demonstrated deterministically.
        self.empty_zones = set(empty_zones or [])
        for z in self.empty_zones:
            if z in self._sim:
                self._sim[z].people_count = 0.0
        self._tick = 0

    def read_all_zones(self) -> BuildingState:
        self._tick += 1
        now = datetime.now(timezone.utc)
        zones: Dict[str, ZoneObservation] = {}
        for z in self.zones:
            sim = self._sim[z]
            sim.step(self.ahu_supply_temp, self._rng)
            if z in self.empty_zones:
                sim.people_count = 0.0  # keep pinned-empty zones vacant across ticks
            ts = now - timedelta(seconds=3600) if z in self.stale_zones else now
            zones[z] = ZoneObservation(
                zone=z,
                people_count=sim.people_count,
                damper_ratio=sim.damper_ratio,
                humidity=round(sim.humidity, 1),
                temperature=round(sim.temperature, 2),
                airflow_actual=round(sim.airflow_actual, 1),
                airflow_setpoint=sim.airflow_setpoint,
                temp_setpoint=sim.temp_setpoint,
                timestamp=ts,
                valid=z not in self.fail_zones,
            )
        return BuildingState(zones=zones, ahu_supply_temp=self.ahu_supply_temp, timestamp=now)

    def write_zone_actions(self, actions: ZoneActions) -> WriteResult:
        z = actions.zone
        if z not in self._sim:
            return WriteResult(zone=z, ok=False, error=f"unknown zone '{z}'")

        written = actions.values()
        if z in self.reject_writes:
            # Simulate a point that ignores the command (priority contention, etc.)
            confirmed = {f: False for f in ACTION_FIELDS}
            return WriteResult(zone=z, ok=True, written=written, confirmed=confirmed)

        sim = self._sim[z]
        sim.temp_setpoint = actions.temp_setpoint
        sim.airflow_setpoint = actions.airflow_setpoint
        sim.damper_ratio = actions.damper_ratio

        rb = self.read_back(z)
        confirmed = {}
        for f in ACTION_FIELDS:
            confirmed[f] = rb is not None and abs(getattr(rb, f) - written[f]) < 1e-6
        return WriteResult(zone=z, ok=True, written=written, confirmed=confirmed)

    def apply_relocation(self, from_zone: str, to_zone: str, count: float) -> None:
        """Simulate an occupant accepting a relocation: move ``count`` people
        from ``from_zone`` to ``to_zone`` (clamped to who's actually there). A
        zone pinned via ``empty_zones`` cannot be re-populated (it models a room
        that is closed / off-limits), so relocations INTO it are ignored."""
        src, dst = self._sim.get(from_zone), self._sim.get(to_zone)
        if src is None or dst is None:
            return
        moved = max(0.0, min(count, src.people_count))
        src.people_count -= moved
        if to_zone not in self.empty_zones:
            dst.people_count += moved

    def read_back(self, zone: str) -> Optional[ZoneObservation]:
        sim = self._sim.get(zone)
        if sim is None:
            return None
        return ZoneObservation(
            zone=zone,
            people_count=sim.people_count,
            damper_ratio=sim.damper_ratio,
            humidity=round(sim.humidity, 1),
            temperature=round(sim.temperature, 2),
            airflow_actual=round(sim.airflow_actual, 1),
            airflow_setpoint=sim.airflow_setpoint,
            temp_setpoint=sim.temp_setpoint,
        )
