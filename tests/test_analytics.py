from decimal import Decimal
from fractions import Fraction

from airport_agent.analytics import (
    AirportPeriod,
    MetricRow,
    OpsTotals,
    capacity_scenario,
    delay_gap_percentage_points,
    extra_seats,
    pooled_utilization,
    rank_airports,
    scenario_departures,
    score_metrics,
)


def _row(code: str, growth: float, utilization: float, volume: int) -> MetricRow:
    return MetricRow(
        code=code,
        growth=growth,
        utilization=utilization,
        volume=volume,
        prior_passengers=100,
        current_passengers=volume,
        prior_seats=100,
        current_seats=100,
        prior_departures=10,
        current_departures=10,
    )


def test_specified_rank_score_is_57_5():
    rows, insufficient = score_metrics(
        [
            _row("X", 0.30, 0.80, 1_000_000),
            _row("Y", 0.10, 0.70, 3_000_000),
            _row("Z", 0.20, 0.90, 2_000_000),
        ],
        (0.40, 0.35, 0.25),
    )
    scored = {row.code: row for row in rows}
    assert insufficient is False
    assert scored["X"].score == 57.5
    assert [row.code for row in rows] == ["Z", "X", "Y"]


def test_ties_share_average_ranks_and_sort_by_code():
    rows, _ = score_metrics(
        [_row("B", 0.20, 0.80, 100), _row("A", 0.20, 0.80, 100), _row("C", 0.10, 0.70, 50)],
        (0.40, 0.35, 0.25),
    )
    tied = [row for row in rows if row.code in {"A", "B"}]
    assert tied[0].score == tied[1].score
    assert [row.code for row in rows if row.score == tied[0].score] == ["A", "B"]


def test_fewer_than_three_peers_has_no_index():
    rows, insufficient = score_metrics(
        [_row("A", 0.2, 0.8, 100), _row("B", 0.1, 0.7, 50)],
        (0.40, 0.35, 0.25),
    )
    assert insufficient is True
    assert all(row.score is None for row in rows)


def test_missing_year_is_not_filled_with_zero():
    ranking = rank_airports(
        [
            AirportPeriod("AAA", 0, 0, 0, False, 100, 100, 10, True, missing_prior_months=(12,), missing_current_months=()),
            AirportPeriod("BBB", 100_000, 150_000, 1_000, True, 110_000, 140_000, 1_000, True),
            AirportPeriod("CCC", 120_000, 160_000, 1_000, True, 130_000, 150_000, 1_000, True),
            AirportPeriod("DDD", 140_000, 180_000, 1_000, True, 150_000, 170_000, 1_000, True),
        ],
        min_prior_passengers=100_000,
    )
    excluded = {item.code: item.reason for item in ranking.excluded}
    assert "AAA" in excluded
    assert "zero" in excluded["AAA"].lower()
    assert "AAA" not in {row.code for row in ranking.rows}


def test_adding_a_peer_changes_scores_so_the_cohort_cannot_be_sliced():
    base = [
        _row("A", 0.50, 0.95, 300),
        _row("B", 0.20, 0.80, 400),
        _row("C", 0.10, 0.70, 200),
    ]
    full, _ = score_metrics(base + [_row("D", 0.05, 0.60, 100)], (0.40, 0.35, 0.25))
    partial, _ = score_metrics(base, (0.40, 0.35, 0.25))
    assert len(full) == 4
    full_score = {row.code: row.score for row in full}["A"]
    partial_score = {row.code: row.score for row in partial}["A"]
    assert full_score != partial_score


def test_pooled_utilization_is_not_an_average_of_rates():
    assert pooled_utilization([(90, 100), (10, 20)]) == Fraction(100, 120)


def test_delay_gap_is_six_percentage_points():
    busy = OpsTotals(depdelay_known=100, delayed_15=18)
    quiet = OpsTotals(depdelay_known=100, delayed_15=12)
    assert delay_gap_percentage_points(busy, quiet) == 6


def test_delay_gap_uses_pooled_counts_not_monthly_rates():
    # 100% of a small month and 0% of a large month is not a 50% airport.
    pooled = OpsTotals(depdelay_known=100, delayed_15=10)
    other = OpsTotals(depdelay_known=100, delayed_15=10)
    assert delay_gap_percentage_points(pooled, other) == 0
    assert pooled.delayed_15 / pooled.depdelay_known == 0.10


def test_capacity_scenario_rounds_each_month_before_summing():
    assert extra_seats(900, 1000, Decimal("0.80")) == 125
    assert scenario_departures(125, 150) == 1
    # 125 and 2 extra seats each need their own departure. Summing seats first would hide that.
    seats, flights, detail = capacity_scenario([(900, 1000), (801, 1000)], Decimal("0.80"), 150)
    assert detail == [(125, 1), (2, 1)]
    assert flights == 2
    assert seats == 127


def test_zero_extra_seats_need_no_departure():
    assert extra_seats(800, 1000, Decimal("0.85")) == 0
    assert scenario_departures(0, 150) == 0
