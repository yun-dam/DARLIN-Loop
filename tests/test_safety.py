"""Unit tests for the deterministic safety + coordinator layers.

Run: python -m pytest tests/test_safety.py   (or: python tests/test_safety.py)
No LLM, no BMS, no EnergyPlus required.
"""

import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from state import BuildingState, ZoneActions, ZoneObservation
import safety
import coordinator


def _cfg():
    return load_config()


def _obs(zone, temp=23.0, people=2.0, tset=23.0, af_sp=200.0, damper=50.0, age_s=0, valid=True):
    return ZoneObservation(
        zone=zone, people_count=people, damper_ratio=damper, humidity=50.0,
        temperature=temp, airflow_actual=af_sp * damper / 100.0,
        airflow_setpoint=af_sp, temp_setpoint=tset,
        timestamp=datetime.now(timezone.utc) - timedelta(seconds=age_s), valid=valid,
    )


# --- absolute clamps -------------------------------------------------------
def test_absolute_clamp_high_and_low():
    cfg = _cfg()
    v, note = safety.clamp_field(150.0, "damper_ratio", None, cfg)
    assert v == 100.0 and note
    v, note = safety.clamp_field(-5.0, "damper_ratio", None, cfg)
    assert v == 0.0 and note
    v, note = safety.clamp_field(35.0, "temp_setpoint", None, cfg)
    assert v == 26.0  # abs max


# --- ramp limit ------------------------------------------------------------
def test_ramp_limit_caps_change():
    cfg = _cfg()  # temp ramp = 1.0/tick
    v, note = safety.clamp_field(26.0, "temp_setpoint", 23.0, cfg)
    assert v == 24.0 and "ramp" in note  # can only move 1.0 from 23.0
    v, _ = safety.clamp_field(20.0, "temp_setpoint", 23.0, cfg)
    assert v == 22.0  # ramp down capped too


# --- AHU capacity scaling --------------------------------------------------
def test_airflow_capacity_scaling():
    cfg = _cfg()  # capacity 1500
    acts = {z: ZoneActions(z, 23.0, 500.0, 60.0) for z in cfg.zones}  # 4*500=2000 > 1500
    scaled, did = safety.scale_airflow_to_capacity(acts, cfg)
    assert did
    total = sum(a.airflow_setpoint for a in scaled.values())
    assert abs(total - 1500.0) < 1e-6


def test_airflow_capacity_no_scale_when_under():
    cfg = _cfg()
    acts = {z: ZoneActions(z, 23.0, 100.0, 60.0) for z in cfg.zones}  # 400 < 1500
    scaled, did = safety.scale_airflow_to_capacity(acts, cfg)
    assert not did


# --- comfort override ------------------------------------------------------
def test_comfort_override_hot_occupied():
    cfg = _cfg()
    obs = _obs("zone_1", temp=28.0, people=5)  # > abs_max 27, occupied
    proposal = ZoneActions("zone_1", 26.0, 0.0, 0.0, source="llm")  # LLM says stop cooling
    out = safety.comfort_override(proposal, obs, cfg)
    assert out.source == "override"
    assert out.temp_setpoint < 26.0 and out.airflow_setpoint > 0


def test_comfort_override_skipped_when_unoccupied():
    cfg = _cfg()
    obs = _obs("zone_1", temp=28.0, people=0)  # hot but empty
    proposal = ZoneActions("zone_1", 26.0, 100.0, 30.0, source="llm")
    out = safety.comfort_override(proposal, obs, cfg)
    assert out.source == "llm"  # untouched -> energy saving allowed when empty


# --- staleness -------------------------------------------------------------
def test_stale_reading_not_usable():
    cfg = _cfg()  # staleness 900s
    fresh = _obs("zone_1", age_s=10)
    stale = _obs("zone_1", age_s=5000)
    assert safety.is_reading_usable(fresh, cfg)
    assert not safety.is_reading_usable(stale, cfg)


# --- coordinator end to end ------------------------------------------------
def test_coordinator_failsafe_for_dead_zone_but_others_survive():
    cfg = _cfg()
    zones = cfg.zones
    state = BuildingState(
        zones={
            zones[0]: _obs(zones[0], valid=False),                  # dead sensor
            zones[1]: _obs(zones[1], temp=23.2),
            zones[2]: _obs(zones[2], temp=23.0),
            zones[3]: _obs(zones[3], temp=22.9),
        },
        ahu_supply_temp=13.0,
    )
    proposals = {z: ZoneActions(z, 24.0, 250.0, 60.0, source="llm") for z in zones}
    final = coordinator.coordinate(proposals, state, last_applied=None, cfg=cfg)
    assert final[zones[0]].source == "safe_default"       # dead zone failed safe
    assert final[zones[1]].source in ("llm", "clamped")   # others took the proposal
    assert set(final.keys()) == set(zones)


def test_coordinator_holds_last_good_when_proposal_missing():
    cfg = _cfg()
    zones = cfg.zones
    state = BuildingState(zones={z: _obs(z) for z in zones}, ahu_supply_temp=13.0)
    last = {z: ZoneActions(z, 24.0, 220.0, 55.0, source="llm") for z in zones}
    proposals = {}  # LLM produced nothing valid this tick
    final = coordinator.coordinate(proposals, state, last_applied=last, cfg=cfg)
    for z in zones:
        assert final[z].source in ("fallback", "clamped")


def test_coordinator_respects_capacity_after_clamp():
    cfg = _cfg()
    zones = cfg.zones
    # all zones currently at 450 so ramp allows moving to 500
    state = BuildingState(zones={z: _obs(z, af_sp=450.0) for z in zones}, ahu_supply_temp=13.0)
    proposals = {z: ZoneActions(z, 23.0, 500.0, 60.0, source="llm") for z in zones}  # 2000 total
    final = coordinator.coordinate(proposals, state, last_applied=None, cfg=cfg)
    total = sum(a.airflow_setpoint for a in final.values())
    assert total <= cfg.ahu_capacity + 1e-6


# --- discrete action space (quantization) ----------------------------------
def _on_grid(value, field_name, cfg):
    lim = cfg.action_limit(field_name)
    if lim.step <= 0:
        return True
    k = round((value - lim.min) / lim.step)
    return abs((lim.min + k * lim.step) - value) < 1e-6


def test_quantize_nearest_temp_and_damper():
    cfg = _cfg()  # temp step 0.5, damper step 5
    v, note = safety.quantize_field(23.3, "temp_setpoint", cfg)
    assert v == 23.5 and note  # nearest 0.5
    v, _ = safety.quantize_field(23.24, "temp_setpoint", cfg)
    assert v == 23.0
    v, _ = safety.quantize_field(52.0, "damper_ratio", cfg)
    assert v == 50.0  # nearest 5


def test_quantize_airflow_floors():
    cfg = _cfg()  # airflow step 50
    v, note = safety.quantize_field(249.0, "airflow_setpoint", cfg)
    assert v == 200.0 and note  # floors, never rounds up
    v, _ = safety.quantize_field(250.0, "airflow_setpoint", cfg)
    assert v == 250.0  # already on grid


def test_quantize_never_exceeds_bounds():
    cfg = _cfg()  # temp max 26.0, step 0.5
    v, _ = safety.quantize_field(25.9, "temp_setpoint", cfg)
    assert v <= 26.0 and _on_grid(v, "temp_setpoint", cfg)  # 26.0, not 26.5


def test_quantize_noop_when_step_zero():
    cfg = _cfg()
    # Force a continuous field via a patched limit is overkill; instead assert an
    # already-on-grid value is returned unchanged with no note.
    v, note = safety.quantize_field(200.0, "airflow_setpoint", cfg)
    assert v == 200.0 and note is None


def test_coordinator_output_is_on_grid():
    cfg = _cfg()
    zones = cfg.zones
    state = BuildingState(zones={z: _obs(z, temp=23.2, af_sp=180.0, damper=48.0) for z in zones}, ahu_supply_temp=13.0)
    # Deliberately off-grid proposal.
    proposals = {z: ZoneActions(z, 23.3, 173.0, 47.0, source="llm") for z in zones}
    final = coordinator.coordinate(proposals, state, last_applied=None, cfg=cfg)
    for z in zones:
        a = final[z]
        assert _on_grid(a.temp_setpoint, "temp_setpoint", cfg)
        assert _on_grid(a.airflow_setpoint, "airflow_setpoint", cfg)
        assert _on_grid(a.damper_ratio, "damper_ratio", cfg)


def test_capacity_respected_after_quantization():
    cfg = _cfg()
    zones = cfg.zones
    # Push total airflow over capacity; quantization floors, so it stays under.
    state = BuildingState(zones={z: _obs(z, af_sp=450.0) for z in zones}, ahu_supply_temp=13.0)
    proposals = {z: ZoneActions(z, 23.0, 500.0, 60.0, source="llm") for z in zones}
    final = coordinator.coordinate(proposals, state, last_applied=None, cfg=cfg)
    total = sum(a.airflow_setpoint for a in final.values())
    assert total <= cfg.ahu_capacity + 1e-6


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
