"""Tests for the MZOCC occupancy-centric-control additions:
setback modes + adjacency (P1/P2), dwell-time (P3), inter-zone coupling (P4),
post-setpoint buffer (P5), and consolidation nudges (P6).

Run: python tests/test_occ.py   (no LLM / BMS / EnergyPlus needed)
"""

import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from state import BuildingHistory, BuildingState, ZoneActions, ZoneObservation
import safety
import coordinator
from occupant.engagement import propose_consolidation


def _cfg():
    return load_config()


def _obs(zone, temp=23.0, people=2.0, tset=23.0, af_sp=200.0, damper=50.0):
    return ZoneObservation(
        zone=zone, people_count=people, damper_ratio=damper, humidity=50.0,
        temperature=temp, airflow_actual=af_sp * damper / 100.0,
        airflow_setpoint=af_sp, temp_setpoint=tset,
        timestamp=datetime.now(timezone.utc), valid=True,
    )


def _state(occ_map, temps=None):
    """occ_map: {zone: people_count}. temps: optional {zone: temperature}."""
    temps = temps or {}
    zones = {z: _obs(z, people=p, temp=temps.get(z, 23.0)) for z, p in occ_map.items()}
    return BuildingState(zones=zones, ahu_supply_temp=13.0)


# --- P1/P2: zone-mode classification --------------------------------------
def test_classify_modes_by_occupancy_and_adjacency():
    cfg = _cfg()
    # zone_1 occupied; zone_2/3 adjacent to it; zone_4 adjacent only to 2/3.
    st = _state({"zone_1": 3, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    assert safety.classify_zone_mode("zone_1", st, cfg) == safety.ZONE_MODE_OCCUPIED
    assert safety.classify_zone_mode("zone_2", st, cfg) == safety.ZONE_MODE_SETBACK_FLOW
    assert safety.classify_zone_mode("zone_3", st, cfg) == safety.ZONE_MODE_SETBACK_FLOW
    assert safety.classify_zone_mode("zone_4", st, cfg) == safety.ZONE_MODE_SETBACK_TEMP


# --- P1: setback-flow airflow floor ---------------------------------------
def test_setback_floor_raises_starved_adjacent_zone():
    cfg = _cfg()
    st = _state({"zone_1": 3, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    floor = float(cfg.get("setback.adjacent_airflow_floor"))
    starved = ZoneActions("zone_2", temp_setpoint=25.0, airflow_setpoint=0.0, damper_ratio=0.0, source="llm")
    out = safety.enforce_setback_floor(starved, "zone_2", st, cfg)
    assert out.airflow_setpoint >= floor and out.damper_ratio > 0


def test_setback_floor_noop_for_occupied_zone():
    cfg = _cfg()
    st = _state({"zone_1": 3, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    a = ZoneActions("zone_1", 23.0, 0.0, 0.0, source="llm")
    assert safety.enforce_setback_floor(a, "zone_1", st, cfg) is a  # untouched


# --- P4: inter-zone setpoint coupling -------------------------------------
def test_coupling_caps_setback_setpoint():
    cfg = _cfg()
    st = _state({"zone_1": 3, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    target = float(cfg.get("comfort.target_temp_c"))
    delta = float(cfg.get("coupling.max_adjacent_setpoint_delta_c"))
    a = ZoneActions("zone_2", temp_setpoint=target + delta + 5, airflow_setpoint=120.0, damper_ratio=25.0, source="llm")
    out = safety.couple_setback_setpoint(a, "zone_2", st, cfg)
    assert abs(out.temp_setpoint - (target + delta)) < 1e-9


def test_coupling_untouched_for_setback_temp_zone():
    cfg = _cfg()
    st = _state({"zone_1": 3, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    a = ZoneActions("zone_4", temp_setpoint=26.0, airflow_setpoint=50.0, damper_ratio=10.0, source="llm")
    assert safety.couple_setback_setpoint(a, "zone_4", st, cfg) is a  # only setback_flow is coupled


# --- P5: post-setpoint buffer ---------------------------------------------
def _hist(cfg, zone, temps, people=3.0):
    h = BuildingHistory(cfg.zones, maxlen=cfg.history_length)
    for t in temps:
        h.append(BuildingState(zones={zone: _obs(zone, temp=t, people=people)}, ahu_supply_temp=13.0))
    return h


def test_buffer_holds_cooling_just_after_entering_band():
    cfg = _cfg()  # target 23, band 0.5 -> hi 23.5; hold_ticks 2
    st = _state({"zone_1": 3}, temps={"zone_1": 23.2})
    h = _hist(cfg, "zone_1", [24.0, 24.0, 23.2])  # was hot, just entered band
    ease = ZoneActions("zone_1", temp_setpoint=25.0, airflow_setpoint=50.0, damper_ratio=10.0, source="llm")
    out = safety.buffer_hold(ease, "zone_1", st, h, cfg)
    assert out.temp_setpoint <= float(cfg.get("comfort.target_temp_c"))   # not allowed to relax
    assert out.airflow_setpoint >= 200.0                                  # held at/above current


def test_buffer_noop_once_settled():
    cfg = _cfg()
    st = _state({"zone_1": 3}, temps={"zone_1": 23.2})
    h = _hist(cfg, "zone_1", [23.2, 23.2, 23.2])  # in band for a while
    ease = ZoneActions("zone_1", temp_setpoint=24.0, airflow_setpoint=50.0, damper_ratio=10.0, source="llm")
    assert safety.buffer_hold(ease, "zone_1", st, h, cfg) is ease  # easing allowed


def test_buffer_noop_without_history():
    cfg = _cfg()
    st = _state({"zone_1": 3}, temps={"zone_1": 23.2})
    ease = ZoneActions("zone_1", 24.0, 50.0, 10.0, source="llm")
    assert safety.buffer_hold(ease, "zone_1", st, None, cfg) is ease


# --- P3: dwell-time --------------------------------------------------------
def test_occupancy_streak_counts_trailing_run():
    cfg = _cfg()
    h = BuildingHistory(cfg.zones)
    for _ in range(3):
        h.append(BuildingState(zones={"zone_1": _obs("zone_1", people=4)}, ahu_supply_temp=13.0))
    assert h.occupancy_streak("zone_1") == ("occupied", 3)
    h.append(BuildingState(zones={"zone_1": _obs("zone_1", people=0)}, ahu_supply_temp=13.0))
    assert h.occupancy_streak("zone_1") == ("empty", 1)


# --- coordinator end-to-end: empty-adjacent zone keeps flow ----------------
def test_coordinator_keeps_flow_in_setback_flow_zone():
    cfg = _cfg()
    st = _state({"zone_1": 4, "zone_2": 0, "zone_3": 0, "zone_4": 0}, temps={"zone_1": 25.0})
    # LLM tries to starve every empty zone to zero flow.
    proposals = {
        "zone_1": ZoneActions("zone_1", 22.5, 400.0, 90.0, source="llm"),
        "zone_2": ZoneActions("zone_2", 26.0, 0.0, 0.0, source="llm"),
        "zone_3": ZoneActions("zone_3", 26.0, 0.0, 0.0, source="llm"),
        "zone_4": ZoneActions("zone_4", 26.0, 0.0, 0.0, source="llm"),
    }
    final = coordinator.coordinate(proposals, st, last_applied=None, cfg=cfg)
    floor = float(cfg.get("setback.adjacent_airflow_floor"))
    assert final["zone_2"].airflow_setpoint >= floor  # adjacent-to-occupied kept alive
    assert final["zone_3"].airflow_setpoint >= floor
    # zone_4 is isolated (setback_temp): no floor, may go to minimum.
    assert final["zone_4"].airflow_setpoint <= final["zone_2"].airflow_setpoint


# --- P6: consolidation nudges ----------------------------------------------
def test_consolidation_suggests_moving_sparse_into_busy():
    cfg = _cfg()
    st = _state({"zone_1": 5, "zone_2": 1, "zone_3": 0, "zone_4": 0})
    nudges = propose_consolidation(st, cfg)
    assert len(nudges) == 1
    n = nudges[0]
    assert n.from_zone == "zone_2" and n.to_zone == "zone_1"  # zone_1 is busiest & adjacent
    assert n.is_valid()


def test_consolidation_skips_when_donor_too_full():
    cfg = _cfg()
    st = _state({"zone_1": 5, "zone_2": 3, "zone_3": 0, "zone_4": 0})  # 3 > max_movable(2)
    assert propose_consolidation(st, cfg) == []


def test_consolidation_needs_two_occupied_zones():
    cfg = _cfg()
    st = _state({"zone_1": 5, "zone_2": 0, "zone_3": 0, "zone_4": 0})
    assert propose_consolidation(st, cfg) == []


# --- P6 live wiring: EngagementManager -------------------------------------
def _engaged_cfg():
    cfg = _cfg()
    cfg.raw.setdefault("engagement", {}).update({
        "enabled": True, "channel": "mock", "propose_every_ticks": 1,
        "mock": {"accept_prob": 1.0, "response_delay_polls": 0, "seed": 0},
    })
    return cfg


def test_engagement_delivers_then_applies_accepted_move():
    from bms.mock import MockBMSDriver
    from occupant.engagement import EngagementManager
    cfg = _engaged_cfg()
    mgr = EngagementManager(cfg)
    assert mgr.enabled and mgr.channel is not None
    drv = MockBMSDriver(cfg.zones, seed=0)
    drv._sim["zone_1"].people_count = 5.0
    drv._sim["zone_2"].people_count = 1.0
    st = _state({"zone_1": 5, "zone_2": 1, "zone_3": 0, "zone_4": 0})

    nudges, _ = mgr.step(st, drv, tick=0)                 # propose + deliver
    assert any(n["from"] == "zone_2" and n["to"] == "zone_1" for n in nudges)

    _, fb = mgr.step(st, drv, tick=1)                     # feedback arrives, accepted
    assert any(f["applied"] and f["response"] == "accepted" for f in fb)
    assert drv._sim["zone_2"].people_count == 0.0         # occupant moved out
    assert drv._sim["zone_1"].people_count == 6.0         # ...and into the busy zone


def test_engagement_dedupes_and_respects_disable():
    from bms.mock import MockBMSDriver
    from occupant.engagement import EngagementManager
    cfg = _engaged_cfg()
    mgr = EngagementManager(cfg)
    drv = MockBMSDriver(cfg.zones, seed=0)
    st = _state({"zone_1": 5, "zone_2": 1, "zone_3": 0, "zone_4": 0})
    mgr.step(st, drv, tick=0)
    nudges2, _ = mgr.step(st, drv, tick=2)                # same nudge not re-sent
    assert nudges2 == []

    off = _cfg()
    off.raw.setdefault("engagement", {}).update({"enabled": False})
    mgr_off = EngagementManager(off)
    assert mgr_off.step(st, drv, tick=0) == ([], [])


def test_mock_empty_zones_pin_occupancy():
    from bms.mock import MockBMSDriver
    cfg = _cfg()
    drv = MockBMSDriver(cfg.zones, seed=1, empty_zones=["zone_3", "zone_4"])
    for _ in range(5):
        st = drv.read_all_zones()
        assert st.zones["zone_3"].people_count == 0.0
        assert st.zones["zone_4"].people_count == 0.0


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
