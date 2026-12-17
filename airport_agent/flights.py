"""Row-level rules for reporting-carrier on-time flights.

Cancelled flights never enter the long-haul numerator or denominator.
Diverted flights that departed are kept, using scheduled distance.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

DELAY_THRESHOLD_MINUTES = 15.0
TAXI_MAX_MINUTES = 1440.0
DISTANCE_MAX_MILES = 12000.0
_MISSING = {"", "na", "n/a", "null", "nan", "none"}


@dataclass(frozen=True)
class InterpretedFlight:
    cancelled: bool
    diverted: bool
    departed: bool
    delay_known: bool
    delayed_15: bool
    taxi_minutes: float | None
    taxi_invalid: bool
    distance_miles: float | None
    distance_invalid: bool


def parse_number(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _MISSING:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def canonical_distance(value: float) -> float:
    rounded = round(value)
    if abs(value - rounded) < 1e-6:
        return float(int(rounded))
    return round(value, 1)


def interpret_flight(
    *,
    cancelled: object,
    diverted: object,
    dep_delay: object,
    dep_time: object,
    taxi_out: object,
    distance: object,
) -> InterpretedFlight:
    cancelled_flag = (parse_number(cancelled) or 0) >= 0.5
    diverted_flag = (parse_number(diverted) or 0) >= 0.5
    delay = parse_number(dep_delay)
    departure_time = parse_number(dep_time)
    taxi = parse_number(taxi_out)
    miles = parse_number(distance)

    delay_known = delay is not None and not cancelled_flag
    delayed = bool(delay_known and delay is not None and delay >= DELAY_THRESHOLD_MINUTES)
    departed = (not cancelled_flag) and (delay is not None or departure_time is not None)

    taxi_minutes = None
    taxi_invalid = False
    if not cancelled_flag and taxi is not None:
        if 0 <= taxi <= TAXI_MAX_MINUTES:
            taxi_minutes = taxi
        else:
            taxi_invalid = True

    distance_miles = None
    distance_invalid = False
    if miles is None:
        distance_invalid = departed
    elif miles <= 0 or miles > DISTANCE_MAX_MILES:
        distance_invalid = departed
    else:
        distance_miles = canonical_distance(miles)

    return InterpretedFlight(
        cancelled=cancelled_flag,
        diverted=diverted_flag and not cancelled_flag,
        departed=departed,
        delay_known=delay_known,
        delayed_15=delayed,
        taxi_minutes=taxi_minutes,
        taxi_invalid=taxi_invalid,
        distance_miles=distance_miles if departed else None,
        distance_invalid=bool(distance_invalid and departed and distance_miles is None),
    )


class FlightAggregator:
    """Counts by origin and month. Flight rows are never joined to airport-month totals."""

    def __init__(self) -> None:
        self.ops: dict[tuple[str, int, int], dict[str, float]] = {}
        self.distances: dict[tuple[str, int, int, float], int] = {}
        self.states: dict[str, Counter[str]] = {}
        self.kept_rows = 0
        self.bad_rows = 0

    def add(self, code: str, year: int, month: int, flight: InterpretedFlight, state: str | None) -> None:
        self.kept_rows += 1
        bucket = self.ops.setdefault(
            (code, year, month),
            {
                "scheduled": 0,
                "cancelled": 0,
                "diverted": 0,
                "noncancelled": 0,
                "depdelay_known": 0,
                "delayed_15": 0,
                "taxi_sum": 0.0,
                "taxi_n": 0,
                "taxi_excluded": 0,
                "departed_valid_distance": 0,
                "departed_missing_distance": 0,
                "departure_unconfirmed": 0,
            },
        )
        if state:
            self.states.setdefault(code, Counter())[state] += 1
        bucket["scheduled"] += 1
        if flight.cancelled:
            bucket["cancelled"] += 1
            return
        bucket["noncancelled"] += 1
        if flight.diverted:
            bucket["diverted"] += 1
        if flight.delay_known:
            bucket["depdelay_known"] += 1
            if flight.delayed_15:
                bucket["delayed_15"] += 1
        if flight.taxi_minutes is not None:
            bucket["taxi_sum"] += flight.taxi_minutes
            bucket["taxi_n"] += 1
        elif flight.taxi_invalid:
            bucket["taxi_excluded"] += 1
        if not flight.departed:
            bucket["departure_unconfirmed"] += 1
            return
        if flight.distance_miles is None:
            bucket["departed_missing_distance"] += 1
            return
        bucket["departed_valid_distance"] += 1
        key = (code, year, month, flight.distance_miles)
        self.distances[key] = self.distances.get(key, 0) + 1

    def distance_pairs(self, code: str, year: int, month: int) -> list[tuple[float, int]]:
        prefix = (code, year, month)
        return [
            (distance, count)
            for (origin, row_year, row_month, distance), count in self.distances.items()
            if (origin, row_year, row_month) == prefix
        ]
