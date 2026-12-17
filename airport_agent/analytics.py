"""Deterministic screening math. No I/O and no model calls."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction


@dataclass(frozen=True)
class AirportPeriod:
    code: str
    prior_passengers: int | None
    prior_seats: int | None
    prior_departures: int | None
    prior_complete: bool
    current_passengers: int | None
    current_seats: int | None
    current_departures: int | None
    current_complete: bool
    missing_prior_months: tuple[int, ...] = ()
    missing_current_months: tuple[int, ...] = ()


@dataclass(frozen=True)
class Exclusion:
    code: str
    reason: str


@dataclass(frozen=True)
class MetricRow:
    code: str
    growth: float
    utilization: float
    volume: int
    prior_passengers: int
    current_passengers: int
    prior_seats: int
    current_seats: int
    prior_departures: int
    current_departures: int
    score: float | None = None
    rank_growth: float | None = None
    rank_utilization: float | None = None
    rank_volume: float | None = None
    position_growth: float | None = None
    position_utilization: float | None = None
    position_volume: float | None = None
    contrib_growth: float | None = None
    contrib_utilization: float | None = None
    contrib_volume: float | None = None

    @property
    def seat_growth(self) -> float | None:
        if self.prior_seats <= 0:
            return None
        return self.current_seats / self.prior_seats - 1

    @property
    def departure_growth(self) -> float | None:
        if self.prior_departures <= 0:
            return None
        return self.current_departures / self.prior_departures - 1


@dataclass(frozen=True)
class Ranking:
    rows: list[MetricRow]
    excluded: list[Exclusion]
    insufficient_peers: bool
    weights: tuple[float, float, float]


@dataclass(frozen=True)
class OpsTotals:
    scheduled: int = 0
    cancelled: int = 0
    diverted: int = 0
    noncancelled: int = 0
    depdelay_known: int = 0
    delayed_15: int = 0
    taxi_sum: float = 0.0
    taxi_n: int = 0

    def pool(self, other: OpsTotals) -> OpsTotals:
        return OpsTotals(
            scheduled=self.scheduled + other.scheduled,
            cancelled=self.cancelled + other.cancelled,
            diverted=self.diverted + other.diverted,
            noncancelled=self.noncancelled + other.noncancelled,
            depdelay_known=self.depdelay_known + other.depdelay_known,
            delayed_15=self.delayed_15 + other.delayed_15,
            taxi_sum=self.taxi_sum + other.taxi_sum,
            taxi_n=self.taxi_n + other.taxi_n,
        )


def average_ranks_ascending(values: list[float]) -> list[float]:
    """1 is the smallest value. Ties receive the average of the ranks they occupy."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(values):
        end = cursor
        while end + 1 < len(values) and values[order[end + 1]] == values[order[cursor]]:
            end += 1
        average = ((cursor + 1) + (end + 1)) / 2
        for position in range(cursor, end + 1):
            ranks[order[position]] = average
        cursor = end + 1
    return ranks


def relative_position(rank: float, count: int) -> float:
    if count < 2:
        raise ValueError("Relative position needs at least two airports.")
    return (rank - 1) / (count - 1)


def screen_airports(
    periods: list[AirportPeriod],
    *,
    min_prior_passengers: int,
) -> tuple[list[MetricRow], list[Exclusion]]:
    eligible: list[MetricRow] = []
    excluded: list[Exclusion] = []
    for period in periods:
        reason = _exclusion_reason(period, min_prior_passengers)
        if reason:
            excluded.append(Exclusion(period.code, reason))
            continue
        assert period.prior_passengers is not None
        assert period.current_passengers is not None
        assert period.current_seats is not None
        assert period.prior_seats is not None
        assert period.prior_departures is not None
        assert period.current_departures is not None
        eligible.append(
            MetricRow(
                code=period.code,
                growth=period.current_passengers / period.prior_passengers - 1,
                utilization=period.current_passengers / period.current_seats,
                volume=period.current_passengers,
                prior_passengers=period.prior_passengers,
                current_passengers=period.current_passengers,
                prior_seats=period.prior_seats,
                current_seats=period.current_seats,
                prior_departures=period.prior_departures,
                current_departures=period.current_departures,
            )
        )
    return eligible, excluded


def _exclusion_reason(period: AirportPeriod, min_prior_passengers: int) -> str | None:
    if not period.prior_complete or not period.current_complete:
        parts = []
        if period.missing_prior_months:
            parts.append(
                "prior-year months "
                + ", ".join(str(month) for month in period.missing_prior_months)
            )
        elif not period.prior_complete:
            parts.append("the prior year")
        if period.missing_current_months:
            parts.append(
                "current-year months "
                + ", ".join(str(month) for month in period.missing_current_months)
            )
        elif not period.current_complete:
            parts.append("the current year")
        return (
            "Incomplete comparable years ("
            + " and ".join(parts)
            + "). Missing months are not treated as zero."
        )
    if (
        period.prior_passengers is None
        or period.current_passengers is None
        or period.prior_seats is None
        or period.current_seats is None
        or period.prior_departures is None
        or period.current_departures is None
    ):
        return "A passenger, seat, or departure total is missing, not zero."
    if period.prior_passengers <= 0:
        return "Prior-year departing passengers are zero, so growth is undefined."
    if period.prior_passengers < min_prior_passengers:
        return (
            f"Prior-year departing passengers were {period.prior_passengers:,}, "
            f"below the {min_prior_passengers:,} screen."
        )
    if period.current_seats <= 0:
        return "Current-year seats are not positive, so seat use is undefined."
    return None


def score_metrics(
    rows: list[MetricRow],
    weights: tuple[float, float, float],
) -> tuple[list[MetricRow], bool]:
    """Score the full list. Fewer than three peers returns raw metrics and no index."""
    if len(rows) < 3:
        return sorted(rows, key=lambda row: row.code), True
    growth_ranks = average_ranks_ascending([row.growth for row in rows])
    use_ranks = average_ranks_ascending([row.utilization for row in rows])
    volume_ranks = average_ranks_ascending([float(row.volume) for row in rows])
    count = len(rows)
    weight_growth, weight_use, weight_volume = weights
    scored: list[MetricRow] = []
    for index, row in enumerate(rows):
        position_growth = relative_position(growth_ranks[index], count)
        position_use = relative_position(use_ranks[index], count)
        position_volume = relative_position(volume_ranks[index], count)
        contrib_growth = 100 * weight_growth * position_growth
        contrib_use = 100 * weight_use * position_use
        contrib_volume = 100 * weight_volume * position_volume
        scored.append(
            replace(
                row,
                score=contrib_growth + contrib_use + contrib_volume,
                rank_growth=growth_ranks[index],
                rank_utilization=use_ranks[index],
                rank_volume=volume_ranks[index],
                position_growth=position_growth,
                position_utilization=position_use,
                position_volume=position_volume,
                contrib_growth=contrib_growth,
                contrib_utilization=contrib_use,
                contrib_volume=contrib_volume,
            )
        )
    scored.sort(key=lambda row: (-(row.score or 0.0), row.code))
    return scored, False


def rank_airports(
    periods: list[AirportPeriod],
    *,
    min_prior_passengers: int,
    weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
) -> Ranking:
    eligible, excluded = screen_airports(periods, min_prior_passengers=min_prior_passengers)
    rows, insufficient = score_metrics(eligible, weights)
    return Ranking(rows, excluded, insufficient, weights)


def scores_tied(left: float | None, right: float | None, tolerance: float = 1e-9) -> bool:
    if left is None or right is None:
        return False
    return abs(left - right) <= tolerance


def strongest_counterargument(row: MetricRow) -> str:
    """One evidence-based reason the leader may not have a terminal bottleneck."""
    passenger_growth = row.growth
    seat_growth = row.seat_growth
    departure_growth = row.departure_growth
    if seat_growth is not None and seat_growth + 1e-12 >= passenger_growth:
        return (
            f"Seats changed by {seat_growth:.1%} while departing passengers changed by "
            f"{passenger_growth:.1%}. The schedule added as much seat capacity as traffic, "
            "so the score is weak evidence that the terminal itself is out of room."
        )
    if row.utilization < 0.80:
        return (
            f"Seat use is {row.utilization:.1%}, so a typical flight still had empty seats. "
            "Growth at that level does not show a terminal bottleneck."
        )
    if departure_growth is not None and departure_growth > passenger_growth + 0.01:
        return (
            f"Departures changed by {departure_growth:.1%} against passenger growth of "
            f"{passenger_growth:.1%}. That looks like added frequency, not fuller aircraft "
            "pressing on the building."
        )
    return (
        "Even rising seat use is a monthly average across the whole airport. It cannot show "
        "whether gates, security, or baggage fail at the peak hour. A high relative score can "
        "be momentum and scale rather than a crowded terminal."
    )


DILIGENCE_ACTION = (
    "Before funding a feasibility study, check peak-hour gate occupancy and airline turn "
    "times against the usable gates. That observation is not in these sources."
)


def pooled_utilization(months: list[tuple[int, int]]) -> Fraction | None:
    """Sum passengers over sum seats. Do not average monthly rates."""
    passengers = 0
    seats = 0
    for month_passengers, month_seats in months:
        passengers += month_passengers
        seats += month_seats
    if seats <= 0:
        return None
    return Fraction(passengers, seats)


def as_utilization(value: float | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def extra_seats(passengers: int, seats: int, utilization: float | Decimal) -> int:
    target = as_utilization(utilization)
    if target <= 0 or target > 1:
        raise ValueError("Utilization must be greater than 0 and at most 1.")
    if passengers < 0 or seats < 0:
        raise ValueError("Passengers and seats cannot be negative.")
    if passengers == 0:
        needed = 0
    else:
        needed = int((Decimal(passengers) / target).to_integral_value(rounding=ROUND_CEILING))
    return max(0, needed - seats)


def scenario_departures(extra: int, seats_per_flight: int) -> int:
    if seats_per_flight <= 0:
        raise ValueError("Seats per flight must be positive.")
    if extra <= 0:
        return 0
    return int(
        (Decimal(extra) / Decimal(seats_per_flight)).to_integral_value(rounding=ROUND_CEILING)
    )


def capacity_scenario(
    months: list[tuple[int, int]],
    utilization: float | Decimal,
    seats_per_flight: int,
) -> tuple[int, int, list[tuple[int, int]]]:
    """Return total extra seats, total rounded departures, and per-month (seats, flights)."""
    total_seats = 0
    total_flights = 0
    detail: list[tuple[int, int]] = []
    for passengers, seats in months:
        month_seats = extra_seats(passengers, seats, utilization)
        month_flights = scenario_departures(month_seats, seats_per_flight)
        total_seats += month_seats
        total_flights += month_flights
        detail.append((month_seats, month_flights))
    return total_seats, total_flights, detail


def long_haul_share(
    distance_counts: list[tuple[float, int]],
    threshold: float,
) -> tuple[int, int]:
    qualifying = 0
    eligible = 0
    for distance, count in distance_counts:
        if count < 0:
            raise ValueError("Flight counts cannot be negative.")
        eligible += count
        if distance >= threshold:
            qualifying += count
    return qualifying, eligible


def delay_rate(ops: OpsTotals) -> Fraction | None:
    if ops.depdelay_known <= 0:
        return None
    return Fraction(ops.delayed_15, ops.depdelay_known)


def cancellation_rate(ops: OpsTotals) -> Fraction | None:
    if ops.scheduled <= 0:
        return None
    return Fraction(ops.cancelled, ops.scheduled)


def mean_taxi_out(ops: OpsTotals) -> float | None:
    if ops.taxi_n <= 0:
        return None
    return ops.taxi_sum / ops.taxi_n


def delay_gap_percentage_points(left: OpsTotals, right: OpsTotals) -> float | None:
    left_rate = delay_rate(left)
    right_rate = delay_rate(right)
    if left_rate is None or right_rate is None:
        return None
    return float((left_rate - right_rate) * 100)


def per_thousand(rate: Fraction | None) -> float | None:
    if rate is None:
        return None
    return float(rate * 1000)


def rate_percent(rate: Fraction | None) -> float | None:
    if rate is None:
        return None
    return float(rate * 100)
