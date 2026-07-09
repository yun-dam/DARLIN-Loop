"""Coordinator: turns raw LLM proposals into safe, jointly-feasible commands.

This is the deterministic layer that OWNS feasibility and safety. The LLM only
proposes; nothing it emits reaches a driver without passing through here.

Per-zone pipeline:
    1. pick a base action  (proposal -> hold-last-good -> safe default)
    2. comfort override     (occupied zone past absolute band -> force safe)
    3. clamp                (per-tick ramp limit + absolute bounds)
Cross-zone:
    4. AHU airflow-capacity scaling  (shared resource), then re-bound airflow

A zone whose reading is unusable (dead/stale sensor) or that has no valid
proposal is failed-safe independently, so one bad zone never voids the others.
"""

from __future__ import annotations

from typing import Dict, Optional

from config import Config
from state import ACTION_FIELDS, BuildingState, ZoneActions
import safety


def _ramp_baseline(
    zone: str,
    state: BuildingState,
    last_applied: Optional[Dict[str, ZoneActions]],
    cfg: Config,
    now,
) -> Optional[Dict[str, float]]:
    """Currently-commanded per-field values used as the ramp baseline."""
    obs = state.zones.get(zone)
    if safety.is_reading_usable(obs, cfg, now=now):
        return {f: getattr(obs, f) for f in ACTION_FIELDS}
    if last_applied and zone in last_applied:
        return last_applied[zone].values()
    return None


def coordinate(
    proposals: Dict[str, ZoneActions],
    state: BuildingState,
    last_applied: Optional[Dict[str, ZoneActions]],
    cfg: Config,
    now=None,
    history=None,
) -> Dict[str, ZoneActions]:
    """Return the final safe action per configured zone.

    ``history`` (optional BuildingHistory) enables the post-setpoint buffer
    guardrail; omit it and that step is skipped (all other steps unaffected)."""
    final: Dict[str, ZoneActions] = {}

    for zone in cfg.zones:
        obs = state.zones.get(zone)
        usable = safety.is_reading_usable(obs, cfg, now=now)
        baseline = _ramp_baseline(zone, state, last_applied, cfg, now)

        # 1. Base action selection.
        if not usable:
            # Dead/stale sensor: we cannot verify comfort -> known safe command.
            base = safety.safe_default_actions(
                zone, cfg, reason="fail-safe: zone reading unusable (dead/stale)"
            )
        elif zone in proposals and proposals[zone] is not None and proposals[zone].numeric_ok():
            base = proposals[zone]
        elif last_applied and zone in last_applied:
            base = ZoneActions(
                zone=zone,
                source="fallback",
                reason="no valid proposal; holding last-good command",
                **last_applied[zone].values(),
            )
        else:
            base = safety.safe_default_actions(
                zone, cfg, reason="no proposal and no history; safe default"
            )

        # 2. Comfort guardrail (only meaningful with a usable reading).
        if usable:
            base = safety.comfort_override(base, obs, cfg)
            # 2b. Occupancy-centric setback guardrails (MZOCC). All feed the
            #     SINGLE clamp below, so ramp/bounds cover every adjustment:
            #       - buffer hold   : don't ease off right after reaching band (P5)
            #       - setback floor : empty-adjacent zone keeps non-zero flow (P1)
            #       - coupling cap  : empty-adjacent zone stays near its neighbor (P4)
            base = safety.buffer_hold(base, zone, state, history, cfg)
            base = safety.enforce_setback_floor(base, zone, state, cfg)
            base = safety.couple_setback_setpoint(base, zone, state, cfg)

        # 3. Ramp + absolute clamp.
        final[zone] = safety.clamp_actions(base, baseline, cfg)

    # 4. Shared-AHU airflow budget across all zones, then re-bound airflow only
    #    (capacity is a hard shared constraint that must win over ramp smoothing).
    final, scaled = safety.scale_airflow_to_capacity(final, cfg)
    if scaled:
        lim = cfg.action_limit("airflow_setpoint")
        for zone, a in final.items():
            v = min(lim.max, max(lim.min, a.airflow_setpoint))
            if v != a.airflow_setpoint:
                a.airflow_setpoint = v
                a.reason += f" | airflow re-bounded to [{lim.min:.0f},{lim.max:.0f}]"

    # 5. Discrete action space: snap every command onto the actuator grid. This
    #    is the LAST step so what we log/write matches the hardware exactly and
    #    isn't knocked off-grid by capacity scaling above. Airflow floors, so the
    #    capacity sum satisfied in step 4 is preserved.
    for zone in final:
        final[zone] = safety.quantize_actions(final[zone], cfg)

    return final
