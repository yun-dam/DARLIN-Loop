"""Deterministic safety layer.

Pure functions the coordinator applies to EVERY action before it can reach
hardware. Nothing here trusts the LLM: absolute clamps, per-tick ramp limits,
shared-AHU airflow-capacity scaling, occupancy-aware comfort guardrails, a
safe-default/fail-safe command, and write read-back verification.

These are the functions that make writing to a real HVAC plant safe; the
EnergyPlus/mock backends never needed them because a simulator can't hurt anyone.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from config import Config
from state import ACTION_FIELDS, ZoneActions, ZoneObservation
from bms.driver import BMSDriver, WriteResult


# --------------------------------------------------------------------------
# Per-field clamps: ramp limit (relative to current commanded value) then
# absolute min/max. Order matters -- ramp first, then hard bounds win last.
# --------------------------------------------------------------------------
def clamp_field(value: float, field_name: str, current: Optional[float], cfg: Config) -> Tuple[float, Optional[str]]:
    lim = cfg.action_limit(field_name)
    note = None
    v = float(value)

    # Ramp limit relative to the currently-commanded value (if known).
    if current is not None:
        lo = current - lim.max_ramp_per_tick
        hi = current + lim.max_ramp_per_tick
        if v > hi:
            note = f"{field_name} ramp-capped {v:.2f}->{hi:.2f}"
            v = hi
        elif v < lo:
            note = f"{field_name} ramp-capped {v:.2f}->{lo:.2f}"
            v = lo

    # Absolute bounds (non-negotiable last line of defense).
    if v > lim.max:
        note = f"{field_name} clamped to max {lim.max:.2f}"
        v = lim.max
    elif v < lim.min:
        note = f"{field_name} clamped to min {lim.min:.2f}"
        v = lim.min

    return v, note


def clamp_actions(
    actions: ZoneActions,
    current: Optional[Dict[str, float]],
    cfg: Config,
) -> ZoneActions:
    """Return a copy of ``actions`` with all 3 fields ramp- and bound-clamped.

    ``current`` is the currently-commanded per-field values (from the latest
    observation) used as the ramp baseline; None disables ramp limiting.
    """
    notes: List[str] = []
    new_vals = {}
    for f in ACTION_FIELDS:
        base = current.get(f) if current else None
        v, note = clamp_field(getattr(actions, f), f, base, cfg)
        new_vals[f] = v
        if note:
            notes.append(note)

    reason = actions.reason
    source = actions.source
    if notes:
        reason = (reason + " | " if reason else "") + "; ".join(notes)
        source = "clamped" if source == "llm" else source
    return ZoneActions(zone=actions.zone, source=source, reason=reason, **new_vals)


# --------------------------------------------------------------------------
# Discrete action space: snap a command onto the grid the actuator accepts,
# {min, min+step, ..., max}. Airflow floors so a shared-AHU capacity sum that
# was satisfied upstream can never be pushed over by rounding; every other
# field snaps to the nearest grid point. step <= 0 leaves the field continuous.
# --------------------------------------------------------------------------
# Fields whose quantization must round DOWN (never up). Airflow floors so the
# per-zone value never grows past what capacity scaling already approved.
_QUANTIZE_FLOOR = ("airflow_setpoint",)


def quantize_field(value: float, field_name: str, cfg: Config) -> Tuple[float, Optional[str]]:
    lim = cfg.action_limit(field_name)
    step = lim.step
    if not step or step <= 0:
        return float(value), None

    origin = lim.min
    k = (float(value) - origin) / step
    if field_name in _QUANTIZE_FLOOR:
        k = math.floor(k + 1e-9)
    else:
        k = math.floor(k + 0.5)  # round half up, deterministic (no banker's rounding)
    q = origin + k * step

    # Snapped value must still respect absolute bounds. Nearest-rounding can land
    # just past max; pull back to the greatest grid point <= max.
    if q > lim.max:
        q = origin + math.floor((lim.max - origin) / step + 1e-9) * step
    if q < lim.min:
        q = lim.min

    note = None
    if abs(q - float(value)) > 1e-9:
        note = f"{field_name} quantized {float(value):.2f}->{q:.2f} (step {step:g})"
    return q, note


def quantize_actions(actions: ZoneActions, cfg: Config) -> ZoneActions:
    """Return a copy of ``actions`` with all 3 fields snapped to the discrete
    actuator grid. No-op for any field whose configured step is 0."""
    notes: List[str] = []
    new_vals = {}
    for f in ACTION_FIELDS:
        v, note = quantize_field(getattr(actions, f), f, cfg)
        new_vals[f] = v
        if note:
            notes.append(note)

    if not notes:
        return actions  # already on-grid; keep the original untouched
    reason = (actions.reason + " | " if actions.reason else "") + "; ".join(notes)
    return ZoneActions(zone=actions.zone, source=actions.source, reason=reason, **new_vals)


# --------------------------------------------------------------------------
# Shared-AHU airflow budget: if the 4 zones together ask for more than the AHU
# can supply, scale everyone down proportionally. Deterministic, not the LLM.
# --------------------------------------------------------------------------
def scale_airflow_to_capacity(actions: Dict[str, ZoneActions], cfg: Config) -> Tuple[Dict[str, ZoneActions], bool]:
    capacity = cfg.ahu_capacity
    total = sum(a.airflow_setpoint for a in actions.values())
    if total <= capacity or total <= 0:
        return actions, False

    factor = capacity / total
    scaled: Dict[str, ZoneActions] = {}
    for z, a in actions.items():
        new_af = a.airflow_setpoint * factor
        note = f"AHU capacity scale x{factor:.3f} ({a.airflow_setpoint:.0f}->{new_af:.0f})"
        scaled[z] = ZoneActions(
            zone=a.zone,
            temp_setpoint=a.temp_setpoint,
            airflow_setpoint=new_af,
            damper_ratio=a.damper_ratio,
            source=a.source,
            reason=(a.reason + " | " if a.reason else "") + note,
        )
    return scaled, True


# --------------------------------------------------------------------------
# Comfort guardrail independent of the LLM: an occupied zone that has drifted
# past the absolute band is forced toward safe cooling regardless of proposal.
# --------------------------------------------------------------------------
def comfort_override(actions: ZoneActions, obs: Optional[ZoneObservation], cfg: Config) -> ZoneActions:
    if obs is None or not obs.numeric_ok():
        return actions

    abs_min = float(cfg.get("comfort.abs_min_temp_c", 20.0))
    abs_max = float(cfg.get("comfort.abs_max_temp_c", 27.0))
    occ_threshold = float(cfg.get("comfort.occupied_threshold", 1.0))
    target = float(cfg.get("comfort.target_temp_c", 23.0))

    occupied = obs.is_occupied(occ_threshold)
    t = obs.temperature

    if occupied and t > abs_max:
        # Too hot in an occupied zone: command aggressive cooling + full airflow.
        lim = cfg.action_limit("temp_setpoint")
        af = cfg.action_limit("airflow_setpoint")
        return ZoneActions(
            zone=actions.zone,
            temp_setpoint=max(lim.min, target - 0.5),
            airflow_setpoint=af.max,
            damper_ratio=cfg.action_limit("damper_ratio").max,
            source="override",
            reason=f"COMFORT OVERRIDE: occupied zone {t:.1f}C > abs_max {abs_max:.1f}C -> force cooling",
        )
    if occupied and t < abs_min:
        # Too cold in an occupied zone: back off cooling.
        af = cfg.action_limit("airflow_setpoint")
        return ZoneActions(
            zone=actions.zone,
            temp_setpoint=min(cfg.action_limit("temp_setpoint").max, target),
            airflow_setpoint=af.min,
            damper_ratio=cfg.action_limit("damper_ratio").min,
            source="override",
            reason=f"COMFORT OVERRIDE: occupied zone {t:.1f}C < abs_min {abs_min:.1f}C -> back off cooling",
        )
    return actions


# --------------------------------------------------------------------------
# Fail-safe / cold-start command from config.
# --------------------------------------------------------------------------
def safe_default_actions(zone: str, cfg: Config, reason: str = "safe default") -> ZoneActions:
    d = cfg.safe_default_actions()
    return ZoneActions(
        zone=zone,
        temp_setpoint=d.get("temp_setpoint", 23.0),
        airflow_setpoint=d.get("airflow_setpoint", 200.0),
        damper_ratio=d.get("damper_ratio", 50.0),
        source="safe_default",
        reason=reason,
    )


def is_reading_usable(obs: Optional[ZoneObservation], cfg: Config, now=None) -> bool:
    """A zone reading is usable only if present, valid, numeric and not stale."""
    if obs is None or not obs.valid or not obs.numeric_ok():
        return False
    max_age = float(cfg.get("safety.staleness_seconds", 900))
    return not obs.is_stale(now=now, max_age_seconds=max_age)


# --------------------------------------------------------------------------
# Occupancy-centric setback (MZOCC, Jacob et al. 2023). Empty zones are NOT
# shut off (the paper's worst strategy) but run in one of two setback modes
# chosen by adjacency to an occupied zone.
# --------------------------------------------------------------------------
ZONE_MODE_OCCUPIED = "occupied"
ZONE_MODE_SETBACK_FLOW = "setback_flow"   # empty, adjacent to occupied -> low non-zero flow
ZONE_MODE_SETBACK_TEMP = "setback_temp"   # empty, isolated -> relaxed setpoint


def classify_zone_mode(zone: str, state, cfg: Config) -> str:
    """Return the setback mode for ``zone`` given whole-building occupancy.

    An unreadable zone defaults to OCCUPIED (conservative: keep conditioning,
    never starve it of airflow on the basis of a bad reading)."""
    occ_threshold = float(cfg.get("comfort.occupied_threshold", 1.0))
    obs = state.zones.get(zone)
    if obs is None or not obs.numeric_ok():
        return ZONE_MODE_OCCUPIED
    if obs.is_occupied(occ_threshold):
        return ZONE_MODE_OCCUPIED
    # Empty: setback_flow if any adjacent zone is occupied, else setback_temp.
    for nb in cfg.adjacency(zone):
        nobs = state.zones.get(nb)
        if nobs is not None and nobs.numeric_ok() and nobs.is_occupied(occ_threshold):
            return ZONE_MODE_SETBACK_FLOW
    return ZONE_MODE_SETBACK_TEMP


def enforce_setback_floor(actions: ZoneActions, zone: str, state, cfg: Config) -> ZoneActions:
    """P1 guarantee: a setback_flow zone (empty, adjacent to an occupied one)
    must keep a non-zero airflow/damper floor. Fully shutting it off causes the
    occupied zone's jet to converge and steal cool air (paper strategy A2, the
    worst). No-op unless setback is enabled and the zone is in setback_flow.

    Note: runs BEFORE AHU-capacity scaling, so a saturated AHU can still scale
    this back down -- capacity is the harder shared constraint."""
    if not cfg.setback_enabled:
        return actions
    if classify_zone_mode(zone, state, cfg) != ZONE_MODE_SETBACK_FLOW:
        return actions
    floor_af = float(cfg.get("setback.adjacent_airflow_floor", 0.0))
    floor_dm = float(cfg.get("setback.flow_damper", 0.0))
    new_af = max(actions.airflow_setpoint, floor_af)
    new_dm = max(actions.damper_ratio, floor_dm)
    if new_af == actions.airflow_setpoint and new_dm == actions.damper_ratio:
        return actions
    note = f"setback-flow floor (adjacent to occupied): airflow>={floor_af:.0f}, damper>={floor_dm:.0f}"
    return ZoneActions(
        zone=actions.zone,
        temp_setpoint=actions.temp_setpoint,
        airflow_setpoint=new_af,
        damper_ratio=new_dm,
        source=actions.source,
        reason=(actions.reason + " | " if actions.reason else "") + note,
    )


def couple_setback_setpoint(actions: ZoneActions, zone: str, state, cfg: Config) -> ZoneActions:
    """P4 inter-zone coupling: a setback_flow zone (empty, adjacent to occupied)
    must not sit far warmer than its occupied neighbor, or cool air leaks across
    the boundary. Cap its setpoint at ``target + coupling.max_adjacent_setpoint_delta_c``.
    Only the empty zone is adjusted; the occupied neighbor's comfort is untouched."""
    if not cfg.setback_enabled:
        return actions
    if classify_zone_mode(zone, state, cfg) != ZONE_MODE_SETBACK_FLOW:
        return actions
    target = float(cfg.get("comfort.target_temp_c", 23.0))
    max_delta = float(cfg.get("coupling.max_adjacent_setpoint_delta_c", float("inf")))
    cap = target + max_delta
    if actions.temp_setpoint <= cap:
        return actions
    note = f"coupling: setback setpoint {actions.temp_setpoint:.1f}->{cap:.1f}C (<= occupied+{max_delta:.1f})"
    return ZoneActions(
        zone=actions.zone,
        temp_setpoint=cap,
        airflow_setpoint=actions.airflow_setpoint,
        damper_ratio=actions.damper_ratio,
        source=actions.source,
        reason=(actions.reason + " | " if actions.reason else "") + note,
    )


def buffer_hold(actions: ZoneActions, zone: str, state, history, cfg: Config) -> ZoneActions:
    """P5 post-setpoint buffer: right after an occupied zone first drops into the
    comfort band, temperature oscillates as adjacent zones couple in. Hold cooling
    (keep setpoint <= target and airflow/damper >= currently-commanded) while the
    zone has only *just* entered the band, so it settles below setpoint instead of
    rebounding. Self-limiting: once the recent window is all in-band, easing
    resumes. No-op without history or when buffer.hold_ticks <= 0."""
    if history is None:
        return actions
    hold = int(cfg.get("buffer.hold_ticks", 0))
    if hold <= 0:
        return actions
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    obs = state.zones.get(zone)
    if obs is None or not obs.numeric_ok() or not obs.is_occupied(occ):
        return actions
    target = float(cfg.get("comfort.target_temp_c", 23.0))
    band = float(cfg.get("comfort.band_c", 0.5))
    hi = target + band
    try:
        samples = history.zone(zone).as_list()
    except KeyError:
        return actions
    if not samples or samples[-1].temperature > hi:
        return actions  # not in band yet -> let the reasoner keep cooling normally
    # Did it enter the band only within the last `hold` ticks?
    window = samples[-(hold + 1):-1]
    if not any(s.temperature > hi for s in window):
        return actions  # settled a while ago -> easing allowed
    new_tset = min(actions.temp_setpoint, target)
    new_af = max(actions.airflow_setpoint, obs.airflow_setpoint)
    new_dm = max(actions.damper_ratio, obs.damper_ratio)
    if (new_tset, new_af, new_dm) == (actions.temp_setpoint, actions.airflow_setpoint, actions.damper_ratio):
        return actions
    note = "post-setpoint buffer: hold cooling (just entered band)"
    return ZoneActions(
        zone=actions.zone,
        temp_setpoint=new_tset,
        airflow_setpoint=new_af,
        damper_ratio=new_dm,
        source=actions.source,
        reason=(actions.reason + " | " if actions.reason else "") + note,
    )


# --------------------------------------------------------------------------
# Write with read-back verification + bounded retry/backoff.
# --------------------------------------------------------------------------
def verify_write(
    driver: BMSDriver,
    actions: ZoneActions,
    cfg: Config,
    sleep=time.sleep,
) -> WriteResult:
    """Write, then confirm via read-back within per-field tolerance; retry with
    backoff up to ``safety.readback_max_retries``. Returns the last result."""
    max_retries = int(cfg.get("safety.readback_max_retries", 3))
    result: WriteResult = driver.write_zone_actions(actions)

    for attempt in range(max_retries):
        rb = driver.read_back(actions.zone)
        if rb is not None:
            confirmed = {}
            for f in ACTION_FIELDS:
                tol = cfg.readback_tolerance(f)
                confirmed[f] = abs(getattr(rb, f) - getattr(actions, f)) <= tol
            result.confirmed = confirmed
            if all(confirmed.values()):
                result.ok = True
                return result
        # Not confirmed: back off and re-issue the write.
        if attempt < max_retries - 1:
            sleep(min(2 ** attempt, 5))
            result = driver.write_zone_actions(actions)

    result.ok = False
    if not result.error:
        result.error = "read-back not confirmed within tolerance"
    return result
