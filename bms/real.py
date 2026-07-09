"""RealBMSDriver -- adapter to the live Building Management System.

BLOCKED (Phase 8) on confirming the deployment's protocol and point map. Once
those are known, implement the three methods below against the transport
(BACnet via BAC0, a vendor REST API, Modbus, or a historian/DB) and fill
``bms.point_map`` in config.yaml.

Expected config shape (config.yaml -> bms.point_map), one entry per zone plus
shared points, mapping our canonical signal names to real point identifiers:

    bms:
      driver: real
      connection: { host: ..., port: ..., ... }   # transport-specific
      point_map:
        shared:
          ahu_supply_temp: "<obj-id / endpoint / register>"
        zones:
          zone_1:
            # reads
            people_count:     "<point>"
            damper_ratio:     "<point>"
            humidity:         "<point>"
            temperature:      "<point>"
            airflow_actual:   "<point>"
            airflow_setpoint: "<point>"    # commanded value read-back
            temp_setpoint:    "<point>"
            # writes (may differ from the read points above)
            write_temp_setpoint:    "<point>"
            write_airflow_setpoint: "<point>"
            write_damper_ratio:     "<point>"

Implementation requirements (see safety.py -- the loop already enforces these,
but the driver must cooperate):
  * read_all_zones(): read every mapped point; on a per-zone read failure set
    ZoneObservation.valid=False (do NOT raise) so the loop fail-safes just that
    zone. Stamp each observation with the BMS source timestamp if available so
    staleness detection works.
  * write_zone_actions(): write the 3 action points. On BACnet, write at an
    explicit priority and be prepared to relinquish (release to local control)
    as the watchdog fail-safe. Honor the caller's dry-run: the control loop only
    calls this when loop.write_enabled is true.
  * read_back(): re-read the three write points so safety.verify_write can
    confirm the actuator actually moved (priority-array contention, read-only
    points and silent rejects are real and must be caught).

Roll-out per the plan: keep write_enabled=false and diff intended-vs-observed;
then enable writes on ONE non-critical zone with read-back before full rollout.
"""

from __future__ import annotations

from typing import Optional

from config import Config
from state import BuildingState, ZoneActions, ZoneObservation
from bms.driver import BMSDriver, WriteResult


class RealBMSDriver(BMSDriver):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.point_map = cfg.get("bms.point_map", {}) or {}
        raise NotImplementedError(
            "RealBMSDriver is blocked (Phase 8) pending the BMS protocol and "
            "point map. See this module's docstring for the required config and "
            "implementation contract. Use bms.driver=mock until then."
        )

    def read_all_zones(self) -> BuildingState:  # pragma: no cover - stub
        raise NotImplementedError

    def write_zone_actions(self, actions: ZoneActions) -> WriteResult:  # pragma: no cover - stub
        raise NotImplementedError

    def read_back(self, zone: str) -> Optional[ZoneObservation]:  # pragma: no cover - stub
        raise NotImplementedError
