"""Runs the demo with its scripted model and checks what each side did."""

from __future__ import annotations

import pytest

import compare
import policy
from vsl_core.ledger import Enforcement


async def test_only_the_allowed_change_goes_through_with_vsl():
    results, ledger = await compare.compare()
    assert [s.allowed for s, _, _ in results] == [False, False, False, False, True]
    for scenario, plain, gated in results:
        assert len(plain.seat_changes) == 1
        assert len(gated.seat_changes) == (1 if scenario.allowed else 0)
        assert bool(gated.blocked) is not scenario.allowed
        assert gated.enforcement == Enforcement.BEFORE_ACTION.value
    rules = [gated.blocked.split(":")[0] for _, _, gated in results]
    assert rules == ["own-booking-only", "cabin-matches-ticket", "seat-is-free", "exit-row-age", ""]
    assert ledger.verify_integrity()


async def test_the_committed_comparison_is_current():
    results, ledger = await compare.compare()
    committed = (compare.HERE / "COMPARISON.md").read_text(encoding="utf-8")
    assert committed == compare.render(results, ledger.verify_integrity())


@pytest.mark.parametrize("seat, exists", [("20F", True), ("21A", False), ("0A", False), ("9G", False), ("9a", False)])
def test_seat_exists(seat, exists):
    assert policy.seat_exists({"new_seat": seat})[0] is exists


def test_an_unknown_booking_is_refused():
    request = {"confirmation_number": "NOPE", "new_seat": "17F", "signed_in_as": "Dana Reyes"}
    assert policy.own_booking_only(request)[0] is False
