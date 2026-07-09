"""Reasoner interface + a deterministic rule-based fallback.

A Reasoner proposes per-zone actions given the current building state and
history. Proposals are only *suggestions*: the coordinator/safety layer clamps
and may override them, so a reasoner never has to worry about hard limits or the
shared-AHU budget.

The rule-based reasoner here needs no LLM and lets the whole loop run and be
tested offline. The coordinated LLM reasoner (reasoning.py) implements the same
`propose` contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

from config import Config
from state import BuildingState, BuildingHistory, ZoneActions
import safety


class Reasoner(ABC):
    @abstractmethod
    def propose(self, state: BuildingState, history: BuildingHistory, cfg: Config) -> Dict[str, ZoneActions]:
        """Return a (possibly partial) map of zone -> proposed ZoneActions.

        Omitting a zone (or returning an invalid action for it) is fine -- the
        coordinator falls back to last-good / safe-default for that zone.
        """
        raise NotImplementedError


class RuleBasedReasoner(Reasoner):
    """Occupancy-aware deterministic policy (MZOCC setback-aware).

    - Empty + adjacent to occupied -> setback_flow: keep LOW non-zero airflow so
      its jet deflects into the occupied zone's jet (paper A3a).
    - Empty + isolated             -> setback_temp: relax setpoint, minimal air (A4b).
    - Occupied hot -> lower setpoint, raise airflow (comfort).
    - Occupied ok  -> hold near target.
    (With setback disabled it falls back to the old "relax + trim airflow".)
    Coordination with the shared AHU is left to the safety capacity scaler.
    """

    def propose(self, state: BuildingState, history: BuildingHistory, cfg: Config) -> Dict[str, ZoneActions]:
        target = float(cfg.get("comfort.target_temp_c", 23.0))
        band = float(cfg.get("comfort.band_c", 0.5))
        relax = float(cfg.get("comfort.unoccupied_relax_c", 2.0))
        occ = float(cfg.get("comfort.occupied_threshold", 1.0))
        af = cfg.action_limit("airflow_setpoint")
        dl = cfg.action_limit("damper_ratio")
        setback_on = cfg.setback_enabled
        sb_temp = float(cfg.get("setback.temp_c", target + relax))
        sb_flow_af = float(cfg.get("setback.flow_airflow", af.min + 0.25 * (af.max - af.min)))
        sb_flow_dm = float(cfg.get("setback.flow_damper", dl.min + 0.25 * (dl.max - dl.min)))
        max_delta = float(cfg.get("coupling.max_adjacent_setpoint_delta_c", relax))

        out: Dict[str, ZoneActions] = {}
        for zone, obs in state.zones.items():
            if not safety.is_reading_usable(obs, cfg):
                continue  # let coordinator fail-safe this zone
            t = obs.temperature
            if not obs.is_occupied(occ):
                if setback_on and safety.classify_zone_mode(zone, state, cfg) == safety.ZONE_MODE_SETBACK_FLOW:
                    # Empty but next to an occupied zone: low non-zero flow, stay
                    # close to the neighbor's setpoint (don't leak cool air).
                    tset = min(sb_temp, target + max_delta)
                    airflow = sb_flow_af
                    damper = sb_flow_dm
                    reason = f"setback_flow (empty, adjacent to occupied); low flow {airflow:.0f}, setpoint {tset:.1f}C"
                elif setback_on:
                    # Empty and isolated: relax setpoint, minimal air.
                    tset = sb_temp
                    airflow = af.min + 0.1 * (af.max - af.min)
                    damper = dl.min + 0.1 * (dl.max - dl.min)
                    reason = f"setback_temp (empty, isolated); relax to {tset:.1f}C, minimal air"
                else:
                    tset = target + relax
                    airflow = af.min + 0.25 * (af.max - af.min)
                    damper = dl.min + 0.25 * (dl.max - dl.min)
                    reason = f"empty zone (ppl={obs.people_count:.0f}); relax to {tset:.1f}C, trim airflow"
            elif t > target + band:
                # Occupied and warm: cool harder.
                tset = target - band
                airflow = af.max
                damper = dl.max
                reason = f"occupied & warm ({t:.1f}C>{target+band:.1f}C); cool to {tset:.1f}C"
            elif t < target - band:
                tset = target
                airflow = af.min + 0.3 * (af.max - af.min)
                damper = dl.min + 0.3 * (dl.max - dl.min)
                reason = f"occupied & cool ({t:.1f}C<{target-band:.1f}C); ease off"
            else:
                tset = target
                airflow = obs.airflow_setpoint
                damper = obs.damper_ratio
                reason = f"occupied & comfortable ({t:.1f}C); hold near {target:.1f}C"

            out[zone] = ZoneActions(
                zone=zone, temp_setpoint=tset, airflow_setpoint=airflow,
                damper_ratio=damper, source="rule", reason="rule: " + reason,
            )
        return out
