"""Demo: occupancy-centric control in action (no LLM / GCP needed).

Runs the real wall-clock loop with the rule-based reasoner and a mock BMS whose
occupancy is pinned, so two things are visible deterministically:

  Scenario A -- setback modes: one occupied zone + three empty. Empty zones
    ADJACENT to the occupied one run SETBACK_FLOW (low non-zero airflow); the
    isolated empty zone runs SETBACK_TEMP (relaxed setpoint, minimal air).

  Scenario B -- live consolidation nudges: two occupied zones (5 and 1 people).
    The engagement loop proposes moving the lone occupant into the busy zone;
    the simulated occupant accepts, and the vacated zone drops to setback.

Run:  python demo_occ.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config
from bms.mock import MockBMSDriver
from reasoners import RuleBasedReasoner
import control_loop


def _mode(cfg, people_by_zone, zone):
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    if people_by_zone.get(zone, 0) >= occ:
        return "OCCUPIED"
    for nb in cfg.adjacency(zone):
        if people_by_zone.get(nb, 0) >= occ:
            return "setback_flow"
    return "setback_temp"


def _run(cfg, driver, ticks):
    records = []
    orig = control_loop.TickLogger.log
    control_loop.TickLogger.log = lambda self, rec: records.append(rec)
    try:
        control_loop.run_loop(cfg, driver=driver, reasoner=RuleBasedReasoner(),
                              max_ticks=ticks, sleep=lambda *_: None)
    finally:
        control_loop.TickLogger.log = orig
    return records


def _print_tick(cfg, rec):
    people = {z: rec["state"]["zones"][z]["people_count"] for z in cfg.zones}
    print(f"  tick {rec['tick']}:")
    print("    zone   | people | mode          | setpoint | airflow | damper | source")
    print("    -------|--------|---------------|----------|---------|--------|-------")
    for z in cfg.zones:
        a = rec["actions"][z]
        print("    %-6s | %6.0f | %-13s | %8.1f | %7.0f | %6.0f | %s"
              % (z, people[z], _mode(cfg, people, z), a["temp_setpoint"],
                 a["airflow_setpoint"], a["damper_ratio"], a["source"]))
    for n in rec.get("nudges", []):
        print(f"    NUDGE  -> {n['from']}->{n['to']}: {n['rationale']}")
    for f in rec.get("feedback", []):
        tag = "APPLIED" if f["applied"] else "noted"
        print(f"    FEEDBACK <- {f['nudge_id']}: {f['response']} ({tag}, comfort={f['comfort_rating']})")


def scenario_a():
    print("\n=== Scenario A: setback modes (1 occupied, 3 empty) ===")
    cfg = load_config()
    cfg.raw["loop"]["min_history_to_act"] = 2
    cfg.raw["loop"]["write_enabled"] = True   # let the mock apply writes so state evolves
    cfg.raw.setdefault("engagement", {})["enabled"] = False  # isolate setback
    drv = MockBMSDriver(cfg.zones, seed=0, empty_zones=["zone_2", "zone_3", "zone_4"])
    drv._sim["zone_1"].people_count = 4.0  # keep zone_1 solidly occupied
    for rec in _run(cfg, drv, ticks=8)[-2:]:
        _print_tick(cfg, rec)


def scenario_b():
    print("\n=== Scenario B: live consolidation nudge (5 + 1 occupants) ===")
    cfg = load_config()
    cfg.raw["loop"]["min_history_to_act"] = 2
    cfg.raw["loop"]["write_enabled"] = True
    eng = cfg.raw.setdefault("engagement", {})
    eng["enabled"] = True
    eng["channel"] = "mock"
    eng.setdefault("mock", {})
    eng["mock"]["accept_prob"] = 1.0        # crisp demo: occupant accepts
    eng["mock"]["response_delay_polls"] = 0
    drv = MockBMSDriver(cfg.zones, seed=0, empty_zones=["zone_3", "zone_4"])
    drv._sim["zone_1"].people_count = 5.0
    drv._sim["zone_2"].people_count = 1.0
    for rec in _run(cfg, drv, ticks=5):
        _print_tick(cfg, rec)


if __name__ == "__main__":
    scenario_a()
    scenario_b()
    print("\n(mock BMS only, no real hardware; full per-tick records in logs/microzone_loop_*.jsonl)")
