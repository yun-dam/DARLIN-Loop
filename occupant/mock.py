"""MockOccupantChannel -- simulates occupants replying to relocation nudges.

Lets the whole occupant-in-the-loop flow (propose -> deliver -> feedback ->
re-optimize) be exercised offline with no real people or messaging backend,
exactly as ``bms/mock.py`` does for the BMS. Fully deterministic given a seed.

Model of a simulated occupant:
  * A delivered nudge sits "pending" for ``response_delay_polls`` polls
    (feedback is asynchronous), then produces exactly one OccupantFeedback.
  * The reply is ``accepted`` with probability ``accept_prob``, else
    ``declined`` -- unless overridden per source zone via ``forced_responses``
    (deterministic tests) -- with a small chance of ``ignored`` (no-show).
  * ``comfort_rating`` is drawn 1-5, skewed higher when the suggestion is taken.

Knobs for testing:
    accept_prob         -- base probability a nudge is accepted (0..1)
    ignore_prob         -- probability the occupant never replies ("ignored")
    response_delay_polls-- polls to wait before a reply is available (>=0)
    forced_responses    -- {from_zone: "accepted"|"declined"|"ignored"} override
"""

from __future__ import annotations

import os
import random
import sys
from typing import Dict, Iterable, List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from state import OccupantFeedback, OccupantNudge  # noqa: E402
from occupant.channel import DeliveryResult, OccupantChannel  # noqa: E402


class _Pending:
    """A delivered nudge awaiting its (delayed) simulated reply."""

    __slots__ = ("nudge", "polls_left")

    def __init__(self, nudge: OccupantNudge, polls_left: int):
        self.nudge = nudge
        self.polls_left = polls_left


class MockOccupantChannel(OccupantChannel):
    def __init__(
        self,
        accept_prob: float = 0.5,
        ignore_prob: float = 0.0,
        response_delay_polls: int = 0,
        seed: int = 0,
        forced_responses: Optional[Dict[str, str]] = None,
    ):
        self.accept_prob = accept_prob
        self.ignore_prob = ignore_prob
        self.response_delay_polls = max(0, int(response_delay_polls))
        self._rng = random.Random(seed)
        self.forced_responses = dict(forced_responses or {})
        self._pending: List[_Pending] = []
        # Audit trail so tests / logs can see everything that was sent.
        self.delivered: List[OccupantNudge] = []

    def deliver(self, nudge: OccupantNudge) -> DeliveryResult:
        if not nudge.is_valid():
            return DeliveryResult(nudge_id=nudge.nudge_id, delivered=False,
                                  error="invalid nudge (bad kind / zones / id)")
        self.delivered.append(nudge)
        self._pending.append(_Pending(nudge, self.response_delay_polls))
        return DeliveryResult(nudge_id=nudge.nudge_id, delivered=True)

    def poll_feedback(self) -> List[OccupantFeedback]:
        """Advance every pending nudge one poll; return replies now due."""
        ready: List[OccupantFeedback] = []
        still_pending: List[_Pending] = []
        for p in self._pending:
            if p.polls_left > 0:
                p.polls_left -= 1
                still_pending.append(p)
            else:
                ready.append(self._simulate_reply(p.nudge))
        self._pending = still_pending
        return ready

    # --- simulated occupant behavior --------------------------------------
    def _simulate_reply(self, nudge: OccupantNudge) -> OccupantFeedback:
        forced = self.forced_responses.get(nudge.from_zone)
        if forced is not None:
            response = forced
        elif self._rng.random() < self.ignore_prob:
            response = "ignored"
        elif self._rng.random() < self.accept_prob:
            response = "accepted"
        else:
            response = "declined"

        if response == "ignored":
            return OccupantFeedback(nudge_id=nudge.nudge_id, response="ignored")

        # Comfort skews higher when the person takes a (presumably better) spot.
        rating = self._rng.randint(3, 5) if response == "accepted" else self._rng.randint(1, 3)
        note = (
            f"moved {nudge.from_zone}->{nudge.to_zone}"
            if response == "accepted"
            else f"stayed in {nudge.from_zone}"
        )
        return OccupantFeedback(
            nudge_id=nudge.nudge_id,
            response=response,
            comfort_rating=rating,
            note=note,
        )

    def pending_count(self) -> int:
        return len(self._pending)
