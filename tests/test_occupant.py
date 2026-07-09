"""Unit tests for the occupant-in-the-loop contracts + mock channel (Phase A).

Run: python -m pytest tests/test_occupant.py   (or: python tests/test_occupant.py)
No LLM, no BMS, no messaging backend required.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state import OccupantFeedback, OccupantNudge
from occupant.mock import MockOccupantChannel


def _nudge(nid="n1", frm="zone_1", to="zone_4"):
    return OccupantNudge(
        nudge_id=nid, from_zone=frm, to_zone=to,
        rationale="zone_4 is cooler and has space",
        expected_benefit="frees zone_1 to coast",
    )


# --- contract validation ---------------------------------------------------
def test_nudge_validity():
    assert _nudge().is_valid()
    assert not _nudge(to="zone_1").is_valid()          # same from/to
    assert not OccupantNudge("", "zone_1", "zone_4", "r").is_valid()  # empty id
    bad_kind = _nudge()
    bad_kind.kind = "teleport"
    assert not bad_kind.is_valid()


def test_feedback_validity():
    assert OccupantFeedback("n1", "accepted", comfort_rating=4).is_valid()
    assert OccupantFeedback("n1", "declined").is_valid()
    assert not OccupantFeedback("n1", "maybe").is_valid()          # bad response
    assert not OccupantFeedback("n1", "accepted", comfort_rating=9).is_valid()  # rating out of range
    assert OccupantFeedback("n1", "accepted").accepted()


# --- delivery --------------------------------------------------------------
def test_deliver_reports_sent_not_compliance():
    ch = MockOccupantChannel(accept_prob=1.0)
    res = ch.deliver(_nudge())
    assert res.delivered and res.error is None
    assert ch.delivered[0].nudge_id == "n1"   # audit trail records the send


def test_deliver_rejects_invalid_nudge():
    ch = MockOccupantChannel()
    res = ch.deliver(_nudge(to="zone_1"))     # same-zone => invalid
    assert not res.delivered and res.error


# --- feedback timing -------------------------------------------------------
def test_immediate_feedback_when_no_delay():
    ch = MockOccupantChannel(accept_prob=1.0, response_delay_polls=0)
    ch.deliver(_nudge())
    fb = ch.poll_feedback()
    assert len(fb) == 1 and fb[0].nudge_id == "n1" and fb[0].accepted()


def test_feedback_is_delayed_by_response_delay():
    ch = MockOccupantChannel(accept_prob=1.0, response_delay_polls=2)
    ch.deliver(_nudge())
    assert ch.poll_feedback() == []           # poll 1: not ready
    assert ch.poll_feedback() == []           # poll 2: not ready
    fb = ch.poll_feedback()                    # poll 3: due
    assert len(fb) == 1 and fb[0].accepted()
    assert ch.pending_count() == 0


# --- simulated behavior ----------------------------------------------------
def test_forced_responses_are_deterministic():
    ch = MockOccupantChannel(forced_responses={"zone_1": "declined", "zone_2": "accepted"})
    ch.deliver(_nudge(nid="a", frm="zone_1"))
    ch.deliver(_nudge(nid="b", frm="zone_2", to="zone_3"))
    fb = {f.nudge_id: f for f in ch.poll_feedback()}
    assert fb["a"].response == "declined"
    assert fb["b"].response == "accepted"


def test_accepted_feedback_has_rating_in_range():
    ch = MockOccupantChannel(accept_prob=1.0)
    ch.deliver(_nudge())
    fb = ch.poll_feedback()[0]
    assert fb.response == "accepted"
    assert fb.comfort_rating is not None and 1 <= fb.comfort_rating <= 5


def test_seed_makes_runs_reproducible():
    def run():
        ch = MockOccupantChannel(accept_prob=0.5, seed=42)
        for i in range(10):
            ch.deliver(_nudge(nid=f"n{i}"))
        return [f.response for f in ch.poll_feedback()]
    assert run() == run()   # identical seed => identical sequence


def test_ignored_nudges_produce_no_move_signal():
    ch = MockOccupantChannel(forced_responses={"zone_1": "ignored"})
    ch.deliver(_nudge(frm="zone_1"))
    fb = ch.poll_feedback()[0]
    assert fb.response == "ignored" and not fb.accepted()
    assert fb.comfort_rating is None   # no reply => no rating


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
