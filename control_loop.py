"""Wall-clock control loop for microzonal DARLIN.

Replaces the EnergyPlus-timestep plugin. Each tick:
    read all zones -> append history -> (reason) -> coordinate/clamp
    -> write (or dry-run log) -> verify -> structured log.

Safety-first: honors the ``loop.write_enabled`` kill switch (dry-run logs the
intended actions without actuating), fails safe per-zone, and gates reasoning
behind a cold-start minimum-history requirement.

Usage:
    python control_loop.py                 # runs against configured driver
    python control_loop.py --ticks 5       # bounded run (testing/commissioning)
    python control_loop.py --interval 2    # override cadence (seconds)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, Optional

from config import Config, load_config
from state import BuildingHistory, BuildingState, ZoneActions
from bms.driver import BMSDriver
import coordinator
import safety
from reasoners import Reasoner, RuleBasedReasoner
from occupant.engagement import EngagementManager


# --------------------------------------------------------------------------
# Factories
# --------------------------------------------------------------------------
def make_driver(cfg: Config) -> BMSDriver:
    kind = str(cfg.get("bms.driver", "mock")).lower()
    if kind == "mock":
        from bms.mock import MockBMSDriver
        return MockBMSDriver(cfg.zones, ahu_supply_temp=float(cfg.get("ahu.supply_temp_c_nominal", 13.0)))
    if kind == "energyplus":
        from bms.energyplus import EnergyPlusBMSDriver  # Phase 7
        return EnergyPlusBMSDriver(cfg)
    if kind == "real":
        from bms.real import RealBMSDriver  # Phase 8
        return RealBMSDriver(cfg)
    raise ValueError(f"Unknown bms.driver '{kind}'")


def make_reasoner(cfg: Config) -> Reasoner:
    if bool(cfg.get("llm.enabled", False)):
        try:
            from reasoning import LLMReasoner  # Phase 5
            return LLMReasoner(cfg)
        except Exception as e:  # missing creds / deps -> safe fallback
            print(f"[control_loop] LLM reasoner unavailable ({e}); using rule-based fallback")
    return RuleBasedReasoner()


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
class TickLogger:
    def __init__(self, cfg: Config):
        base = os.path.dirname(os.path.abspath(__file__))
        self.dir = os.path.join(base, str(cfg.get("logging.dir", "logs")))
        os.makedirs(self.dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.dir, f"microzone_loop_{ts}.jsonl")

    def log(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


# --------------------------------------------------------------------------
# One tick
# --------------------------------------------------------------------------
def run_tick(
    cfg: Config,
    driver: BMSDriver,
    reasoner: Reasoner,
    history: BuildingHistory,
    last_applied: Optional[Dict[str, ZoneActions]],
    logger: Optional[TickLogger] = None,
    engagement: Optional[EngagementManager] = None,
    tick: int = 0,
    pretty: bool = False,
) -> Dict[str, ZoneActions]:
    now = datetime.now(timezone.utc)
    state: BuildingState = driver.read_all_zones()
    history.append(state)

    # Cold-start gate: don't reason until every zone has minimum history.
    warmed = history.min_len() >= cfg.min_history_to_act
    proposals: Dict[str, ZoneActions] = {}
    if warmed:
        try:
            proposals = reasoner.propose(state, history, cfg)
        except Exception as e:
            print(f"[control_loop] reasoner error ({e}); coordinator will fail-safe")
            proposals = {}

    final = coordinator.coordinate(proposals, state, last_applied, cfg, now=now, history=history)

    # Apply (or dry-run) each zone independently.
    write_enabled = cfg.write_enabled
    write_records = []
    for zone, action in final.items():
        if write_enabled:
            result = safety.verify_write(driver, action, cfg)
            write_records.append({
                "zone": zone, "actuated": True, "ok": result.ok,
                "confirmed": result.confirmed, "error": result.error,
            })
        else:
            write_records.append({"zone": zone, "actuated": False, "dry_run": True})

    # Occupant-in-the-loop engagement: propose relocation nudges, poll feedback,
    # apply accepted moves. Runs AFTER HVAC actuation so it never delays control.
    nudge_records, feedback_records, eng_status = ([], [], None)
    if engagement is not None:
        nudge_records, feedback_records = engagement.step(state, driver, tick)
        eng_status = engagement.status(state)  # always captured, even with no events

    if pretty:
        from tick_display import format_tick
        print(format_tick(cfg, tick, state, final, nudge_records, feedback_records, eng_status))

    if logger:
        logger.log({
            "timestamp": now.isoformat(),
            "tick": tick,
            "warmed": warmed,
            "write_enabled": write_enabled,
            "state": state.to_dict(),
            "actions": {z: a.to_dict() for z, a in final.items()},
            "writes": write_records,
            "engagement": eng_status,
            "nudges": nudge_records,
            "feedback": feedback_records,
        })

    return final


# --------------------------------------------------------------------------
# Loop driver
# --------------------------------------------------------------------------
def run_loop(
    cfg: Config,
    driver: Optional[BMSDriver] = None,
    reasoner: Optional[Reasoner] = None,
    max_ticks: Optional[int] = None,
    sleep=time.sleep,
    pretty: bool = False,
) -> None:
    driver = driver or make_driver(cfg)
    reasoner = reasoner or make_reasoner(cfg)
    history = BuildingHistory(cfg.zones, maxlen=cfg.history_length)
    logger = TickLogger(cfg)
    engagement = EngagementManager(cfg)
    last_applied: Optional[Dict[str, ZoneActions]] = None

    mode = "WRITE-ENABLED" if cfg.write_enabled else "DRY-RUN"
    eng = f"{cfg.get('engagement.channel')} channel" if engagement.enabled else "off"
    print(f"[control_loop] starting ({mode}); driver={cfg.get('bms.driver')} "
          f"reasoner={type(reasoner).__name__} engagement={eng} interval={cfg.interval_seconds}s")
    print(f"[control_loop] logging to {logger.path}")

    driver.open()
    engagement.open()
    try:
        tick = 0
        while max_ticks is None or tick < max_ticks:
            last_applied = run_tick(cfg, driver, reasoner, history, last_applied, logger,
                                    engagement=engagement, tick=tick, pretty=pretty)
            if not pretty:
                _print_tick(tick, last_applied, cfg)
            tick += 1
            if max_ticks is None or tick < max_ticks:
                sleep(cfg.interval_seconds)
    except KeyboardInterrupt:
        print("[control_loop] interrupted; exiting")
    finally:
        engagement.close()
        driver.close()


def _print_tick(tick: int, actions: Dict[str, ZoneActions], cfg: Config) -> None:
    parts = []
    for z in cfg.zones:
        a = actions.get(z)
        if a:
            parts.append(f"{z}:{a.temp_setpoint:.1f}C/{a.airflow_setpoint:.0f}/{a.damper_ratio:.0f}%[{a.source}]")
    print(f"[tick {tick}] " + "  ".join(parts))


def main():
    ap = argparse.ArgumentParser(description="Microzonal DARLIN control loop")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--ticks", type=int, default=None, help="bounded number of ticks (default: run forever)")
    ap.add_argument("--interval", type=float, default=None, help="override loop interval seconds")
    ap.add_argument("--pretty", action="store_true",
                    help="rich per-tick display (control vars + rationale + occupant nudges) for demos")
    args = ap.parse_args()

    if args.pretty:
        # Quiet noisy third-party deprecation chatter so the demo display is clean.
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning)

    cfg = load_config(args.config)
    if args.interval is not None:
        cfg.raw.setdefault("loop", {})["interval_seconds"] = args.interval
    run_loop(cfg, max_ticks=args.ticks, pretty=args.pretty)


if __name__ == "__main__":
    main()
