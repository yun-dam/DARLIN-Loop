"""EnergyPlusBMSDriver -- physics-backed backend for regression testing.

Purpose: dropping EnergyPlus for the real BMS loses the physics oracle that told
us whether a decision actually held comfort / saved energy. This driver restores
a closed loop for offline regression testing of *control quality* (something the
MockBMSDriver, which has no real physics, cannot provide).

ARCHITECTURE NOTE (why this is a scaffold, not finished here):
EnergyPlus owns its own clock and *calls* the plugin each timestep; our new
control loop instead wants to *pull* state and *push* actions on a wall-clock
tick. Bridging the two requires co-simulation: run EnergyPlus via
``pyenergyplus.api.EnergyPlusAPI`` on a background thread and hand off across the
callback boundary with a two-queue + threading.Event handshake:

    read_all_zones():  block until the plugin callback has published this
                       timestep's 9-signal snapshot to `state_q`, return it.
    write_zone_actions(): put the 3 actions on `action_q`; the callback applies
                       them via set_actuator_value and advances the sim.

The per-zone sensor/actuator handle logic to reuse lives in
energyplus_plugin.py:
  * handle acquisition            -> energyplus_plugin.py:106-148
  * per-zone reads (T_in, etc.)   -> energyplus_plugin.py:164-185
  * actuator writes               -> energyplus_plugin.py:178, 255
The NEW 9 signals additionally need these EnergyPlus output variables / actuators
wired in the IDF and acquired here:
  * People Occupant Count                          (people_count)
  * Zone Air Terminal VAV Damper Position          (damper_ratio)
  * Zone Air Relative Humidity                     (humidity)
  * Zone Mean Air Temperature                      (temperature)
  * System Node Temperature @ AHU supply node      (ahu_supply_temp, shared)
  * System Node Mass Flow Rate @ terminal          (airflow_actual)
  * AirTerminal:SingleDuct:VAV flow-rate actuator  (airflow_setpoint action)
  * VAV damper actuator                            (damper_ratio action)
  * Zone Temperature Control / Cooling Setpoint    (temp_setpoint action; exists)

Completing and testing this driver requires a local EnergyPlus install
(pyenergyplus), so it is intentionally left as a documented stub.
"""

from __future__ import annotations

from typing import Optional

from config import Config
from state import BuildingState, ZoneActions, ZoneObservation
from bms.driver import BMSDriver, WriteResult


class EnergyPlusBMSDriver(BMSDriver):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        raise NotImplementedError(
            "EnergyPlusBMSDriver is a documented scaffold (Phase 7). It needs a "
            "local EnergyPlus / pyenergyplus install and the co-simulation "
            "queue+Event handshake described in this module's docstring. Use "
            "bms.driver=mock for offline development."
        )

    def read_all_zones(self) -> BuildingState:  # pragma: no cover - stub
        raise NotImplementedError

    def write_zone_actions(self, actions: ZoneActions) -> WriteResult:  # pragma: no cover - stub
        raise NotImplementedError

    def read_back(self, zone: str) -> Optional[ZoneObservation]:  # pragma: no cover - stub
        raise NotImplementedError
