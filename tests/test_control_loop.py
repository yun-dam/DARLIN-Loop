"""Integration tests for the wall-clock control loop against the mock driver.

Run: python tests/test_control_loop.py   (no LLM / BMS / EnergyPlus needed)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from bms.mock import MockBMSDriver
from reasoners import RuleBasedReasoner
import control_loop


def _cfg(write_enabled):
    cfg = load_config()
    cfg.raw.setdefault("loop", {})["write_enabled"] = write_enabled
    cfg.raw["loop"]["min_history_to_act"] = 2  # warm up quickly for tests
    return cfg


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


def test_dry_run_produces_actions_without_actuating():
    cfg = _cfg(write_enabled=False)
    drv = MockBMSDriver(cfg.zones, seed=1)
    recs = _run(cfg, drv, ticks=5)
    assert len(recs) == 5
    last = recs[-1]
    assert set(last["actions"].keys()) == set(cfg.zones)
    assert all(w["actuated"] is False for w in last["writes"])  # dry-run: nothing written


def test_write_enabled_confirms_writes():
    cfg = _cfg(write_enabled=True)
    drv = MockBMSDriver(cfg.zones, seed=2)  # no rejects
    recs = _run(cfg, drv, ticks=4)
    last = recs[-1]
    assert all(w["actuated"] for w in last["writes"])
    assert all(w["ok"] for w in last["writes"])  # read-back confirmed


def test_rejecting_zone_fails_readback_verification():
    # Read-back rejection is precise only when the commanded value differs from
    # the current state (commanding an unchanged value is unverifiable).
    import safety
    from state import ZoneActions
    cfg = _cfg(write_enabled=True)
    rej, good = cfg.zones[2], cfg.zones[0]
    drv = MockBMSDriver(cfg.zones, seed=3, reject_writes=[rej])
    drv.read_all_zones()  # initialize sim (starts near 23/200/50)

    changed = dict(temp_setpoint=25.0, airflow_setpoint=350.0, damper_ratio=90.0)
    r_rej = safety.verify_write(drv, ZoneActions(rej, **changed), cfg, sleep=lambda *_: None)
    r_good = safety.verify_write(drv, ZoneActions(good, **changed), cfg, sleep=lambda *_: None)
    assert r_rej.ok is False and not r_rej.all_confirmed()   # ignored write detected
    assert r_good.ok is True and r_good.all_confirmed()      # good zone lands + confirms


def test_stale_zone_is_failsafed_others_controlled():
    cfg = _cfg(write_enabled=False)
    drv = MockBMSDriver(cfg.zones, seed=4, stale_zones=[cfg.zones[1]])
    recs = _run(cfg, drv, ticks=4)
    last = recs[-1]
    assert last["actions"][cfg.zones[1]]["source"] == "safe_default"  # stale -> fail-safe
    # a fresh occupied/empty zone should be driven by the rule reasoner
    assert last["actions"][cfg.zones[0]]["source"] in ("rule", "override", "clamped", "fallback")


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
