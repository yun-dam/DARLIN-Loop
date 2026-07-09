"""Tests for the coordinated LLM reasoner's prompt + parser.

No live LLM: a fake client returns canned strings (well-formed, JSON-in-prose,
malformed, and partially-bad). Run: python tests/test_reasoning.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_config
from state import BuildingState, ZoneObservation, BuildingHistory
import reasoning
import coordinator


def _state(cfg):
    zones = {
        z: ZoneObservation(z, people_count=(0 if i == 3 else 3), damper_ratio=50, humidity=50,
                           temperature=23.5, airflow_actual=100, airflow_setpoint=200, temp_setpoint=23.0)
        for i, z in enumerate(cfg.zones)
    }
    return BuildingState(zones=zones, ahu_supply_temp=13.0)


def _good_reply(cfg):
    return json.dumps({
        "zones": {z: {"temp_setpoint": 23.5, "airflow_setpoint": 240, "damper_ratio": 55, "reason": "ok"}
                  for z in cfg.zones},
        "reason": "balanced",
    })


def test_prompt_mentions_all_zones_and_ahu():
    cfg = load_config()
    hist = BuildingHistory(cfg.zones)
    st = _state(cfg)
    hist.append(st)
    p = reasoning.build_coordinated_prompt(st, hist, cfg)
    for z in cfg.zones:
        assert z in p
    assert "AHU" in p and "JSON" in p


def test_parser_accepts_wellformed():
    cfg = load_config()
    out = reasoning.parse_llm_response(_good_reply(cfg), cfg)
    assert set(out.keys()) == set(cfg.zones)
    assert out[cfg.zones[0]].source == "llm"


def test_parser_extracts_json_from_prose():
    cfg = load_config()
    text = "Here is my plan:\n" + _good_reply(cfg) + "\nThanks!"
    out = reasoning.parse_llm_response(text, cfg)
    assert set(out.keys()) == set(cfg.zones)


def test_parser_skips_only_the_bad_zone():
    cfg = load_config()
    blob = {
        "zones": {
            cfg.zones[0]: {"temp_setpoint": 23.0, "airflow_setpoint": 200, "damper_ratio": 50},
            cfg.zones[1]: {"temp_setpoint": "oops", "airflow_setpoint": 200, "damper_ratio": 50},  # bad
            cfg.zones[2]: {"airflow_setpoint": 200, "damper_ratio": 50},                             # missing temp
            cfg.zones[3]: {"temp_setpoint": 24.0, "airflow_setpoint": 150, "damper_ratio": 40},
        },
        "reason": "mixed",
    }
    out = reasoning.parse_llm_response(json.dumps(blob), cfg)
    assert cfg.zones[0] in out and cfg.zones[3] in out
    assert cfg.zones[1] not in out and cfg.zones[2] not in out  # bad zones dropped independently


def test_malformed_json_raises():
    cfg = load_config()
    try:
        reasoning.parse_llm_response("not json at all", cfg)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_reasoner_with_injected_client_end_to_end():
    cfg = load_config()
    reasoner = reasoning.LLMReasoner(cfg, client=lambda prompt: _good_reply(cfg))
    hist = BuildingHistory(cfg.zones)
    st = _state(cfg)
    hist.append(st)
    proposals = reasoner.propose(st, hist, cfg)
    # feed through coordinator to prove the full path is safe/feasible
    final = coordinator.coordinate(proposals, st, last_applied=None, cfg=cfg)
    assert set(final.keys()) == set(cfg.zones)
    assert sum(a.airflow_setpoint for a in final.values()) <= cfg.ahu_capacity + 1e-6


def test_partially_bad_reply_lets_coordinator_fallback():
    cfg = load_config()
    # only zone_0 valid; others dropped -> coordinator holds last-good for them
    bad = json.dumps({"zones": {cfg.zones[0]: {"temp_setpoint": 23.0, "airflow_setpoint": 200, "damper_ratio": 50}}})
    reasoner = reasoning.LLMReasoner(cfg, client=lambda prompt: bad)
    hist = BuildingHistory(cfg.zones)
    st = _state(cfg)
    hist.append(st)
    proposals = reasoner.propose(st, hist, cfg)
    assert set(proposals.keys()) == {cfg.zones[0]}
    last = {z: __import__("state").ZoneActions(z, 24.0, 220.0, 55.0) for z in cfg.zones}
    final = coordinator.coordinate(proposals, st, last_applied=last, cfg=cfg)
    assert final[cfg.zones[0]].source in ("llm", "clamped")
    assert final[cfg.zones[1]].source in ("fallback", "clamped")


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
