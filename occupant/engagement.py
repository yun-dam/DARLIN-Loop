"""Occupant consolidation proposer (P6).

Turns the MZOCC finding "concentrate occupants so more zones can be set back"
(Nagarathinam et al.; Jacob et al. 2023) into concrete relocation nudges. This
is a PROPOSER only -- it returns OccupantNudge suggestions; delivery, occupant
consent and feedback live in the OccupantChannel (occupant/channel.py). Nothing
here moves anyone; occupants are always free to decline.

Net-benefit gate (deterministic, not delegated to any LLM): only suggest
emptying an occupied zone when
  * it holds few enough occupants to be worth moving (``max_movable_occupancy``),
  * a busier occupied zone exists to absorb them (its cooling is already "paid"),
so vacating the donor lets it drop into an energy-saving setback mode.
"""

from __future__ import annotations

import os
import sys
from typing import List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import Config  # noqa: E402
from state import BuildingState, OccupantNudge  # noqa: E402
from bms.driver import BMSDriver  # noqa: E402


def propose_consolidation(state: BuildingState, cfg: Config) -> List[OccupantNudge]:
    """Return relocation nudges that consolidate scattered occupants.

    Empty list when consolidation is disabled, fewer than two zones are
    occupied, or no move passes the net-benefit gate."""
    if not bool(cfg.get("consolidation.enabled", False)):
        return []
    occ = float(cfg.get("comfort.occupied_threshold", 1.0))
    max_movable = float(cfg.get("consolidation.max_movable_occupancy", 2))

    occupied = []  # (zone, people_count), usable readings only
    for z in cfg.zones:
        o = state.zones.get(z)
        if o is not None and o.numeric_ok() and o.is_occupied(occ):
            occupied.append((z, float(o.people_count)))
    if len(occupied) < 2:
        return []

    busiest_zone, busiest_people = max(occupied, key=lambda zp: zp[1])
    people_by_zone = dict(occupied)

    nudges: List[OccupantNudge] = []
    for donor, people in occupied:
        if donor == busiest_zone:
            continue
        if people > max_movable:
            continue  # too many to bother moving
        if busiest_people < people:
            continue  # net-benefit gate: absorb into an equal-or-busier zone

        # Prefer an ADJACENT occupied zone (shorter, easier move); otherwise the
        # busiest occupied zone overall.
        to = busiest_zone
        adj_occupied = [(zz, people_by_zone[zz]) for zz in cfg.adjacency(donor) if zz in people_by_zone]
        if adj_occupied:
            to = max(adj_occupied, key=lambda zp: zp[1])[0]
        if to == donor:
            continue

        nudges.append(
            OccupantNudge(
                nudge_id=f"consolidate-{donor}->{to}",
                from_zone=donor,
                to_zone=to,
                rationale=(
                    f"{donor} has only {people:.0f} occupant(s); moving to {to} "
                    f"lets {donor} run in energy-saving setback."
                ),
                expected_benefit=(
                    f"frees {donor} to setback instead of conditioning it for {people:.0f} occupant(s)."
                ),
            )
        )
    return nudges


# --------------------------------------------------------------------------
# Live engagement manager: drives the occupant-in-the-loop cycle each tick.
# --------------------------------------------------------------------------
class EngagementManager:
    """Per-tick occupant loop: poll feedback (apply accepted relocations to the
    driver) then propose + deliver consolidation nudges. Channel-agnostic and a
    clean no-op when disabled, so the control loop can always call it."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = bool(cfg.get("engagement.enabled", False))
        self.every = max(1, int(cfg.get("engagement.propose_every_ticks", 1)))
        self.channel = self._make_channel(cfg) if self.enabled else None
        self._sent: dict = {}  # nudge_id -> OccupantNudge (dedupe + resolve feedback)

    @staticmethod
    def _make_channel(cfg: Config):
        kind = str(cfg.get("engagement.channel", "none")).lower()
        if kind == "mock":
            from occupant.mock import MockOccupantChannel
            return MockOccupantChannel(
                accept_prob=float(cfg.get("engagement.mock.accept_prob", 0.5)),
                response_delay_polls=int(cfg.get("engagement.mock.response_delay_polls", 0)),
                seed=int(cfg.get("engagement.mock.seed", 0)),
            )
        return None  # "none": engagement wired but silent (production default)

    def status(self, state: BuildingState) -> dict:
        """A per-tick engagement snapshot for display/logging, so the occupant
        loop is always visible even on ticks with no new nudge or feedback."""
        occ = float(self.cfg.get("comfort.occupied_threshold", 1.0))
        occupied, people = 0, 0.0
        for o in state.zones.values():
            if o is not None and o.numeric_ok():
                people += o.people_count
                if o.is_occupied(occ):
                    occupied += 1
        pending = self.channel.pending_count() if hasattr(self.channel, "pending_count") else 0
        return {
            "enabled": self.channel is not None,
            "occupied": occupied,
            "zones": len(self.cfg.zones),
            "people": people,
            "pending": pending,
            "delivered_total": len(self._sent),
        }

    def open(self) -> None:
        if self.channel:
            self.channel.open()

    def close(self) -> None:
        if self.channel:
            self.channel.close()

    def step(self, state: BuildingState, driver: BMSDriver, tick: int):
        """Return (nudge_records, feedback_records) for this tick's log."""
        if not self.channel:
            return [], []

        # 1. Feedback that arrived since last tick. Accepted relocations feed
        #    back into occupancy via the driver (mock moves people; real no-op).
        feedback_recs = []
        for fb in self.channel.poll_feedback():
            nudge = self._sent.get(fb.nudge_id)
            applied = False
            if fb.accepted() and nudge is not None:
                obs = state.zones.get(nudge.from_zone)
                count = float(obs.people_count) if obs is not None else 1.0
                driver.apply_relocation(nudge.from_zone, nudge.to_zone, count)
                applied = True
            feedback_recs.append({
                "nudge_id": fb.nudge_id, "response": fb.response,
                "comfort_rating": fb.comfort_rating, "applied": applied,
            })

        # 2. Propose + deliver new consolidation nudges (cadence-gated, deduped
        #    so a declined suggestion is never re-sent -- respects opt-out).
        nudge_recs = []
        if tick % self.every == 0:
            for n in propose_consolidation(state, self.cfg):
                if n.nudge_id in self._sent:
                    continue
                res = self.channel.deliver(n)
                if res.delivered:
                    self._sent[n.nudge_id] = n
                    nudge_recs.append({
                        "nudge_id": n.nudge_id, "from": n.from_zone,
                        "to": n.to_zone, "rationale": n.rationale,
                    })
        return nudge_recs, feedback_recs

