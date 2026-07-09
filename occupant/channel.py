"""OccupantChannel abstract interface.

Every delivery backend (mock, Slack, app, email) implements this so the
engagement loop is oblivious to *how* a nudge reaches a person and *how* their
reply comes back. It deliberately mirrors ``bms/driver.py``:

    BMSDriver.write_zone_actions  <->  OccupantChannel.deliver
    BMSDriver.read_all_zones      <->  OccupantChannel.poll_feedback

Two properties that separate this from the BMS driver and MUST shape every
implementation:

  * Delivery != compliance. ``deliver`` succeeding means the message was SENT,
    never that the occupant moved. Occupancy change is confirmed only by the
    real ``people_count`` sensor on a later tick.
  * Feedback is asynchronous. ``poll_feedback`` returns whatever replies have
    arrived since the last poll (possibly none, possibly for older nudges).
"""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from state import OccupantFeedback, OccupantNudge  # noqa: E402


@dataclass
class DeliveryResult:
    """Outcome of attempting to deliver one nudge to an occupant."""

    nudge_id: str
    delivered: bool          # True = message SENT (not that the occupant complied)
    error: Optional[str] = None


class OccupantChannel(ABC):
    """Backend contract for delivering nudges and collecting feedback."""

    @abstractmethod
    def deliver(self, nudge: OccupantNudge) -> DeliveryResult:
        """Send one nudge to its target occupant. Returns delivery status only.
        Must NOT block waiting for a human reply -- replies arrive via
        ``poll_feedback`` on later ticks."""
        raise NotImplementedError

    @abstractmethod
    def poll_feedback(self) -> List[OccupantFeedback]:
        """Return feedback that has arrived since the previous call (may be
        empty). Each item's ``nudge_id`` links it back to a delivered nudge."""
        raise NotImplementedError

    # Optional lifecycle hooks; default no-ops (parity with BMSDriver).
    def open(self) -> None:  # pragma: no cover - trivial
        pass

    def close(self) -> None:  # pragma: no cover - trivial
        pass
