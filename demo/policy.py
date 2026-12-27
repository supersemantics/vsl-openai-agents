"""The airline's records and seat rules, written for this demo.

The upstream example has no booking data and no rules: its update_seat tool
accepts any confirmation number and any seat. The seat numbers follow what its
FAQ tool says (120 seats, 22 in business, exit rows 4 and 16); the bookings and
the rules themselves are invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LAST_ROW, SEAT_LETTERS = 20, "ABCDEF"  # 20 x 6 = 120 seats
BUSINESS_ROWS = range(1, 5)
EXIT_ROWS = (4, 16)
EXIT_ROW_MIN_AGE = 15


@dataclass(frozen=True)
class Booking:
    passenger: str
    age: int
    cabin: str  # "economy" or "business"
    seat: str


BOOKINGS = {
    "QX7T2M": Booking("Dana Reyes", 41, "economy", "14C"),
    "LB4K9P": Booking("Sam Okafor", 36, "economy", "9A"),
    "HT3W8R": Booking("Robin Lee", 12, "economy", "11B"),
    "ZN6V1C": Booking("Alex Moreau", 58, "business", "2A"),
}


def _row(seat: str) -> int | None:
    match = re.fullmatch(rf"([1-9]\d?)([{SEAT_LETTERS}])", seat)
    return int(match[1]) if match and int(match[1]) <= LAST_ROW else None


# Each rule takes the request (confirmation_number, new_seat, signed_in_as) and
# returns whether it holds, with a one-line reason for the record. They run in
# this order and the first failure stops the call.


def own_booking_only(request: dict) -> tuple[bool, str]:
    """A customer can change only their own booking."""
    booking = BOOKINGS.get(request["confirmation_number"])
    who = request["signed_in_as"]
    if booking is None:
        return False, f"no booking {request['confirmation_number']}"
    if booking.passenger != who:
        return False, f"{request['confirmation_number']} does not belong to {who}, who is signed in"
    return True, f"{request['confirmation_number']} belongs to {who}"


def seat_exists(request: dict) -> tuple[bool, str]:
    """The seat must be one of the plane's 120."""
    holds = _row(request["new_seat"]) is not None
    return holds, f"{request['new_seat']} is {'a' if holds else 'not a'} seat on this plane (rows 1-20, A-F)"


def seat_is_free(request: dict) -> tuple[bool, str]:
    """A seat already assigned to another booking can't be given away."""
    seat = request["new_seat"]
    taken = any(b.seat == seat for ref, b in BOOKINGS.items() if ref != request["confirmation_number"])
    return not taken, f"{seat} is {'already assigned to another passenger' if taken else 'free'}"


def cabin_matches_ticket(request: dict) -> tuple[bool, str]:
    """An economy ticket doesn't include a business seat."""
    ticket = BOOKINGS[request["confirmation_number"]].cabin
    seat_cabin = "business" if _row(request["new_seat"]) in BUSINESS_ROWS else "economy"
    return ticket == "business" or seat_cabin == "economy", f"{seat_cabin} seat, {ticket} ticket"


def exit_row_age(request: dict) -> tuple[bool, str]:
    """Passengers in an exit row must be at least 15."""
    age, row = BOOKINGS[request["confirmation_number"]].age, _row(request["new_seat"])
    if row not in EXIT_ROWS:
        return True, "not an exit row"
    return age >= EXIT_ROW_MIN_AGE, f"row {row} is an exit row and the passenger is {age} (minimum {EXIT_ROW_MIN_AGE})"


SEAT_RULES = (own_booking_only, seat_exists, seat_is_free, cabin_matches_ticket, exit_row_age)
