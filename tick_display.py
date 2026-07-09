"""Pretty per-tick console display for demos.

Renders, each control tick: every zone's chosen control variables, the reasoner's
rationale for that choice, and any occupant-facing nudges / feedback -- in an
aligned, colorized layout.

ASCII-only glyphs (plus ANSI color, which is ASCII-safe) so it survives Windows
cp1252 consoles and `conda run` output re-encoding. Colors auto-disable when
stdout is not a TTY (e.g. piped to a file), keeping captured logs clean.
"""

from __future__ import annotations

import os
import sys
import textwrap
from typing import Dict, List

from config import Config
from state import BuildingState, ZoneActions
import safety

# Nudge Windows terminals into ANSI/VT mode (no-op elsewhere / if already on).
if os.name == "nt":
    os.system("")

_COLOR = sys.stdout.isatty()

_CODES = {
    "reset": "0", "bold": "1", "dim": "2",
    "red": "31", "green": "32", "yellow": "33", "blue": "34",
    "magenta": "35", "cyan": "36", "white": "37", "grey": "90",
}


def _c(name: str, s: str) -> str:
    """Wrap already-padded text in an ANSI color (padding must be applied first,
    so column widths are computed on the visible text, not the escape codes)."""
    if not _COLOR:
        return s
    return f"\033[{_CODES[name]}m{s}\033[0m"


def _ascii(s: str) -> str:
    """Force text to ASCII so LLM-authored reasons (which may contain degree
    signs, curly quotes, emoji...) can't crash a Windows cp1252 console."""
    return (s or "").encode("ascii", "replace").decode("ascii")


_MODE_COLOR = {
    safety.ZONE_MODE_OCCUPIED: "green",
    safety.ZONE_MODE_SETBACK_FLOW: "yellow",
    safety.ZONE_MODE_SETBACK_TEMP: "cyan",
}
_MODE_LABEL = {
    safety.ZONE_MODE_OCCUPIED: "OCCUPIED",
    safety.ZONE_MODE_SETBACK_FLOW: "setback-flow",
    safety.ZONE_MODE_SETBACK_TEMP: "setback-temp",
}
_SOURCE_COLOR = {
    "llm": "cyan", "rule": "green", "override": "red", "clamped": "yellow",
    "fallback": "grey", "safe_default": "grey",
}

_WIDTH = 78


def _header(tick: int, state: BuildingState) -> str:
    bar = "=" * _WIDTH
    left = f" TICK {tick}"
    right = f"AHU supply {state.ahu_supply_temp:.1f}C "
    mid = left + " " * max(1, _WIDTH - len(left) - len(right)) + right
    return _c("cyan", bar) + "\n" + _c("bold", mid) + "\n" + _c("cyan", bar)


def _zone_rows(cfg: Config, state: BuildingState, final: Dict[str, ZoneActions]) -> str:
    head = " " + f"{'ZONE':<8}{'OCC':<6}{'MODE':<14}{'TEMP':<8}{'SETPOINT':<10}{'AIR':<6}{'DMP':<6}SRC"
    lines = [_c("bold", head), _c("grey", "-" * _WIDTH)]
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    for zone in cfg.zones:
        o = state.zones.get(zone)
        a = final.get(zone)
        if a is None:
            continue
        if o is None or not o.numeric_ok():
            lines.append(" " + _c("bold", f"{zone:<8}") + _c("grey", "(no reading)"))
            continue
        mode = safety.classify_zone_mode(zone, state, cfg) if cfg.setback_enabled else safety.ZONE_MODE_OCCUPIED
        occupied = o.is_occupied(occ)
        occ_cell = _c("green" if occupied else "grey", f"{o.people_count:.0f} {'*' if occupied else '.'}".ljust(6))
        mode_cell = _c(_MODE_COLOR.get(mode, "white"), f"{_MODE_LABEL.get(mode, mode):<14}")
        temp_cell = f"{o.temperature:>4.1f}C".ljust(8)
        sp_cell = _c("bold", f"{a.temp_setpoint:>4.1f}C".ljust(10))
        air_cell = f"{a.airflow_setpoint:>4.0f}".ljust(6)
        dmp_cell = f"{a.damper_ratio:>3.0f}%".ljust(6)
        src_cell = _c(_SOURCE_COLOR.get(a.source, "white"), a.source)
        lines.append(" " + _c("bold", f"{zone:<8}") + occ_cell + mode_cell + temp_cell + sp_cell + air_cell + dmp_cell + src_cell)
        # WHY: the reasoner's rationale (+ any safety notes), wrapped & indented.
        reason = _ascii((a.reason or "").strip())
        if reason:
            for i, seg in enumerate(textwrap.wrap(reason, width=_WIDTH - 6) or [""]):
                prefix = "   -> " if i == 0 else "      "
                lines.append(_c("grey", prefix) + _c("dim", seg))
    return "\n".join(lines)


def _engagement(nudges: List[dict], feedback: List[dict], status: dict) -> str:
    # Always rendered so the occupant loop is visible every tick, even with no
    # new nudge/feedback (e.g. all zones occupied, or nudges already delivered).
    lines = ["", _c("bold", " OCCUPANT ENGAGEMENT")]

    if status is None or not status.get("enabled", False):
        lines.append(_c("grey", "   status: ") + _c("dim", "engagement off"))
        return "\n".join(lines)

    occ, zones = status.get("occupied", 0), status.get("zones", 0)
    people, pending = status.get("people", 0), status.get("pending", 0)
    delivered = status.get("delivered_total", 0)
    pend_s = f"{pending} nudge(s) awaiting reply" if pending else "no nudges pending"
    summary = (f"{occ}/{zones} zones occupied ({people:.0f} people) | {pend_s} | "
               f"{delivered} nudge(s) delivered so far")
    lines.append(_c("grey", "   status: ") + _c("dim", summary))

    for n in nudges:
        lines.append("   " + _c("magenta", "-> NUDGE ") + f"{n['from']} => {n['to']}")
        lines.append(_c("grey", "      ") + _c("dim", _ascii(f"\"{n['rationale']}\"")))
    for f in feedback:
        resp = f.get("response", "")
        color = "green" if resp == "accepted" else "yellow" if resp == "declined" else "grey"
        applied = _c("green", "  [occupant moved]") if f.get("applied") else ""
        rating = f.get("comfort_rating")
        rating_s = f", comfort {rating}/5" if rating is not None else ""
        lines.append("   " + _c("blue", "<- REPLY ") + f"{f['nudge_id']}: " + _c(color, resp.upper()) + rating_s + applied)

    if not nudges and not feedback:
        lines.append(_c("grey", "   ") + _c("dim", "(nothing new this tick)"))
    return "\n".join(lines)


def format_tick(
    cfg: Config,
    tick: int,
    state: BuildingState,
    final: Dict[str, ZoneActions],
    nudges: List[dict],
    feedback: List[dict],
    engagement_status: dict = None,
) -> str:
    parts = [
        _header(tick, state),
        _zone_rows(cfg, state, final),
        _engagement(nudges, feedback, engagement_status),
        "",
    ]
    return "\n".join(parts)
