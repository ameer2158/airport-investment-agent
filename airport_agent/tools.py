"""Execute a validated action against the snapshot. Every number comes from here."""

from __future__ import annotations

from dataclasses import dataclass, field

from airport_agent.analytics import (
    DILIGENCE_ACTION,
    AirportPeriod,
    MetricRow,
    OpsTotals,
    cancellation_rate,
    capacity_scenario,
    delay_gap_percentage_points,
    delay_rate,
    long_haul_share,
    mean_taxi_out,
    per_thousand,
    pooled_utilization,
    rank_airports,
    rate_percent,
    score_metrics,
    scores_tied,
    strongest_counterargument,
)
from airport_agent.errors import AnalystError
from airport_agent.models import Action
from airport_agent.session import SessionMemory
from airport_agent.snapshot import DataStore
from airport_agent.sources import (
    NEW_ENGLAND_STATES,
    ONTIME_FIELDS_URL,
    ONTIME_ZIP_PATTERN,
    T100_URL,
    NTAD_URL,
)

MONTH_NAMES = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
T100_POPULATION = (
    "T-100 origin segment totals, domestic and international. "
    "This is a different population from the domestic reporting-carrier flights."
)
ONTIME_POPULATION = (
    "Domestic flights by reporting carriers. International flights, non-reporting "
    "carriers, and most cargo operations are not in this file."
)


@dataclass
class ToolResult:
    kind: str
    facts: dict
    assumptions: list[str] = field(default_factory=list)
    result_ids: list[str] = field(default_factory=list)
    sources: list[tuple[str, str]] = field(default_factory=list)


def execute(action: Action, store: DataStore, memory: SessionMemory) -> ToolResult:
    if action.intent == "clarify":
        return ToolResult("clarify", {"message": action.clarification or ""}, action.assumptions)
    if action.intent == "rank_airports":
        return _rank(action, store)
    if action.intent == "compare_congestion":
        return _congestion(action, store)
    if action.intent == "long_haul_share":
        return _long_haul(action, store)
    if action.intent == "assess_demand_pressure":
        return _demand(action, store, memory)
    if action.intent == "explain_result":
        return _explain(action, store, memory)
    raise AnalystError("That request is outside the tools this agent can run.")


def _rank(action: Action, store: DataStore) -> ToolResult:
    prior_year, current_year = _traffic_years(action, store)
    months = _required_months(action, store, current_year, prior_year)
    codes = _cohort_codes(action, store)
    periods = [
        _period_for(store, code, prior_year, current_year, months) for code in codes
    ]
    ranking = rank_airports(
        periods,
        min_prior_passengers=action.min_prior_passengers,
        weights=action.weights.as_tuple(),
    )
    rows = [_metric_dict(row, store) for row in ranking.rows]
    excluded = [
        {"code": item.code, "name": store.name_of(item.code), "reason": item.reason}
        for item in ranking.excluded
    ]
    region_codes = _region_directory_codes(action, store)
    without_traffic = len([code for code in region_codes if code not in store.commercial_codes])
    gap = None
    tie = False
    if len(rows) >= 2 and rows[0].get("score") is not None:
        gap = rows[0]["score"] - rows[1]["score"]
        tie = scores_tied(rows[0]["score"], rows[1]["score"])
    counter = ""
    if ranking.rows and not ranking.insufficient_peers:
        counter = strongest_counterargument(ranking.rows[0])
    facts = {
        "kind": "ranking",
        "rows": rows,
        "excluded": excluded,
        "insufficient_peers": ranking.insufficient_peers,
        "eligible_count": len(rows),
        "facilities_without_traffic": without_traffic,
        "weights": {
            "growth": ranking.weights[0],
            "utilization": ranking.weights[1],
            "volume": ranking.weights[2],
        },
        "min_prior_passengers": action.min_prior_passengers,
        "current_year": current_year,
        "prior_year": prior_year,
        "months": months,
        "region": action.region,
        "lead_gap": gap,
        "tie": tie,
        "counterargument": counter,
        "diligence": DILIGENCE_ACTION,
        "population": T100_POPULATION,
    }
    return ToolResult(
        "ranking",
        facts,
        list(action.assumptions),
        [row["code"] for row in rows],
        _sources(facts),
    )


def _congestion(action: Action, store: DataStore) -> ToolResult:
    _require_commercial(store, action.airports)
    year = action.flight_year or _default_flight_year(store)
    requested = action.months or store.flight_month_numbers(year)
    if not requested:
        raise AnalystError(f"The snapshot has no on-time flights in {year}.")
    common, missing = _common_months(store, action.airports, year, requested)
    if not common:
        absent = [code for code in action.airports if not _ops_months(store, code, year)]
        if absent:
            names = " and ".join(f"{store.name_of(code)} ({code})" for code in absent)
            verb = "has" if len(absent) == 1 else "have"
            raise AnalystError(
                f"{names} {verb} no on-time rows in {year}, so I will not compare a "
                "different period or treat the missing months as zero."
            )
        raise AnalystError(
            "Those airports have no common on-time months in the requested window, "
            "so I will not compare different periods."
        )
    sides = []
    for code in action.airports:
        ops = _pool_ops(store, code, year, common)
        sides.append(_ops_dict(store, code, ops))
    gap = delay_gap_percentage_points(
        _ops_from_dict(sides[0]),
        _ops_from_dict(sides[1]),
    )
    worse = {
        "delay": _worse_code(sides, "delay_rate"),
        "taxi": _worse_code(sides, "taxi_mean"),
        "cancellations": _worse_code(sides, "cancel_rate"),
    }
    available = [name for name, code in worse.items() if code is not None]
    agree = len({worse[name] for name in available}) <= 1 if available else False
    facts = {
        "kind": "congestion",
        "airports": sides,
        "year": year,
        "months": common,
        "missing_months": missing,
        "delay_gap_pp": gap,
        "worse": worse,
        "indicators_agree": agree,
        "focus": action.focus,
        "population": ONTIME_POPULATION,
    }
    return ToolResult(
        "congestion",
        facts,
        list(action.assumptions),
        list(action.airports),
        _sources(facts),
    )


def _long_haul(action: Action, store: DataStore) -> ToolResult:
    code = action.airports[0]
    _require_commercial(store, [code])
    year = action.flight_year or _default_flight_year(store)
    requested = action.months or store.flight_month_numbers(year)
    if not requested:
        raise AnalystError(f"The snapshot has no on-time flights in {year}.")
    present = set(_ops_months(store, code, year))
    months = [month for month in requested if month in present]
    missing = [month for month in requested if month not in present]
    if not months:
        raise AnalystError(
            f"{store.name_of(code)} has no on-time departures in the requested months."
        )
    pairs = _distance_pairs(store, code, year, months)
    qualifying, eligible = long_haul_share(pairs, action.long_haul_miles)
    observed = [distance for distance, count in pairs if count > 0]
    ops = _pool_ops(store, code, year, months)
    percent = None if eligible == 0 else 100 * qualifying / eligible
    facts = {
        "kind": "long_haul",
        "code": code,
        "name": store.name_of(code),
        "threshold": action.long_haul_miles,
        "qualifying": qualifying,
        "eligible": eligible,
        "percent": percent,
        "max_distance": max(observed) if observed else None,
        "missing_distance": int(ops.departed_missing_distance) if hasattr(ops, "departed_missing_distance") else 0,
        "cancelled": ops.cancelled,
        "diverted": ops.diverted,
        "year": year,
        "months": months,
        "missing_months": missing,
        "population": ONTIME_POPULATION,
    }
    # OpsTotals doesn't carry missing distance. Pull it from the frame.
    facts["missing_distance"] = _sum_ops_column(store, code, year, months, "departed_missing_distance")
    facts["cancelled"] = _sum_ops_column(store, code, year, months, "cancelled")
    facts["diverted"] = _sum_ops_column(store, code, year, months, "diverted")
    return ToolResult(
        "long_haul",
        facts,
        list(action.assumptions),
        [code],
        _sources(facts),
    )


def _demand(action: Action, store: DataStore, memory: SessionMemory) -> ToolResult:
    code = action.airports[0]
    _require_commercial(store, [code])
    current_year = action.current_year or int(store.manifest.get("default_current_year"))
    prior_year = action.prior_year or int(store.manifest.get("default_prior_year"))
    months = action.months or store.traffic_months(current_year)
    if not months:
        raise AnalystError(f"The snapshot has no T-100 months in {current_year}.")
    current_rows = _month_rows(store, code, current_year, months)
    prior_rows = _month_rows(store, code, prior_year, months)
    present = [row for row in current_rows if row is not None]
    missing = [month for month, row in zip(months, current_rows) if row is None]
    if not present:
        raise AnalystError(
            f"{store.name_of(code)} has no T-100 months in that window. "
            "Missing months were not treated as zero."
        )
    util_months = [(row["passengers"], row["seats"]) for row in present if row["seats"] > 0]
    pooled = pooled_utilization(util_months)
    extra_seats, flights, detail = capacity_scenario(
        [(row["passengers"], row["seats"]) for row in present],
        action.target_utilization,
        action.seats_per_flight,
    )
    month_detail = []
    detail_index = 0
    for row in present:
        seats_extra, month_flights = detail[detail_index]
        detail_index += 1
        month_util = None
        if row["seats"] > 0:
            month_util = row["passengers"] / row["seats"]
        month_detail.append(
            {
                "year": current_year,
                "month": row["month"],
                "passengers": row["passengers"],
                "seats": row["seats"],
                "departures": row["departures"],
                "utilization": month_util,
                "extra_seats": seats_extra,
                "scenario_flights": month_flights,
            }
        )
    growth = _growth_pair(current_rows, prior_rows, months)
    peak_passengers = max(month_detail, key=lambda item: item["passengers"])
    usable = [item for item in month_detail if item["utilization"] is not None]
    peak_util = max(usable, key=lambda item: item["utilization"]) if usable else None
    flight_year = action.flight_year or _default_flight_year(store)
    flight_months = [month for month in months if month in set(store.flight_month_numbers(flight_year))]
    disruption = None
    if flight_months and code in set(store.ops["code"].astype(str)):
        ops = _pool_ops(store, code, flight_year, flight_months)
        if ops.scheduled:
            disruption = {
                "year": flight_year,
                "months": flight_months,
                "delay_rate": rate_percent(delay_rate(ops)),
                "delay_numerator": ops.delayed_15,
                "delay_denominator": ops.depdelay_known,
                "cancel_rate": rate_percent(cancellation_rate(ops)),
                "cancelled": ops.cancelled,
                "scheduled": ops.scheduled,
                "population": ONTIME_POPULATION,
            }
    previous = None
    if (
        memory.topic == "demand"
        and memory.payload
        and memory.payload.get("code") == code
        and memory.payload.get("scenario", {}).get("target") != action.target_utilization
    ):
        previous = memory.payload["scenario"]
    scenario = {
        "target": action.target_utilization,
        "seats_per_flight": action.seats_per_flight,
        "extra_seats": extra_seats,
        "flights": flights,
        "months_used": len(present),
    }
    if previous:
        scenario["previous_target"] = previous["target"]
        scenario["previous_flights"] = previous["flights"]
        scenario["previous_extra_seats"] = previous["extra_seats"]
        scenario["delta_flights"] = flights - previous["flights"]
        scenario["delta_seats"] = extra_seats - previous["extra_seats"]
    facts = {
        "kind": "demand",
        "code": code,
        "name": store.name_of(code),
        "current_year": current_year,
        "prior_year": prior_year,
        "months": months,
        "missing_months": missing,
        "pooled_utilization": None if pooled is None else float(pooled),
        "pooled_passengers": sum(item[0] for item in util_months),
        "pooled_seats": sum(item[1] for item in util_months),
        "growth": growth,
        "peak_passengers": peak_passengers,
        "peak_utilization": peak_util,
        "month_detail": month_detail,
        "disruption": disruption,
        "scenario": scenario,
        "population": T100_POPULATION,
    }
    return ToolResult("demand", facts, list(action.assumptions), [code], _sources(facts))


def _explain(action: Action, store: DataStore, memory: SessionMemory) -> ToolResult:
    mode = action.explain_mode or "why"
    if mode in {"why_first", "equal_weights", "compare_top_two"}:
        return _explain_ranking(mode, store, memory)
    if memory.topic is None or memory.payload is None:
        raise AnalystError("Ask a question first, then ask why.")
    facts = {
        "kind": "why",
        "topic": memory.topic,
        "payload": memory.payload,
        "result_ids": list(memory.result_ids),
    }
    return ToolResult("why", facts, list(action.assumptions), list(memory.result_ids), _sources(memory.payload))


def _explain_ranking(mode: str, store: DataStore, memory: SessionMemory) -> ToolResult:
    metrics = [_metric_from_dict(row) for row in memory.cohort]
    base_weights = memory.weights or (0.40, 0.35, 0.25)
    base_rows, base_short = score_metrics(metrics, base_weights)
    if mode == "equal_weights":
        weights = (1 / 3, 1 / 3, 1 / 3)
    else:
        weights = base_weights
    scored, insufficient = score_metrics(metrics, weights)
    rows = [_metric_dict(row, store) for row in scored]
    base = [_metric_dict(row, store) for row in base_rows]

    def winners(items: list[dict]) -> list[str]:
        if insufficient or not items or items[0].get("score") is None:
            return []
        top = items[0]["score"]
        return [item["code"] for item in items if scores_tied(item["score"], top)]

    facts = {
        "kind": "ranking_explain",
        "mode": mode,
        "rows": rows,
        "baseline_rows": base,
        "insufficient_peers": insufficient or base_short,
        "eligible_count": len(rows),
        "weights": {"growth": weights[0], "utilization": weights[1], "volume": weights[2]},
        "baseline_weights": {
            "growth": base_weights[0],
            "utilization": base_weights[1],
            "volume": base_weights[2],
        },
        "winner_changed": winners(rows) != winners(base),
        "baseline_winners": winners(base),
        "winners": winners(rows),
        "counterargument": strongest_counterargument(scored[0]) if scored and not insufficient else "",
        "diligence": DILIGENCE_ACTION,
    }
    return ToolResult(
        "ranking_explain",
        facts,
        [],
        [row["code"] for row in rows],
        _sources(facts),
    )


def _metric_dict(row: MetricRow, store: DataStore) -> dict:
    return {
        "code": row.code,
        "name": store.name_of(row.code),
        "growth": row.growth,
        "utilization": row.utilization,
        "volume": row.volume,
        "prior_passengers": row.prior_passengers,
        "current_passengers": row.current_passengers,
        "prior_seats": row.prior_seats,
        "current_seats": row.current_seats,
        "prior_departures": row.prior_departures,
        "current_departures": row.current_departures,
        "seat_growth": row.seat_growth,
        "departure_growth": row.departure_growth,
        "score": row.score,
        "rank_growth": row.rank_growth,
        "rank_utilization": row.rank_utilization,
        "rank_volume": row.rank_volume,
        "position_growth": row.position_growth,
        "position_utilization": row.position_utilization,
        "position_volume": row.position_volume,
        "contrib_growth": row.contrib_growth,
        "contrib_utilization": row.contrib_utilization,
        "contrib_volume": row.contrib_volume,
    }


def _metric_from_dict(row: dict) -> MetricRow:
    return MetricRow(
        code=row["code"],
        growth=row["growth"],
        utilization=row["utilization"],
        volume=int(row["volume"]),
        prior_passengers=int(row["prior_passengers"]),
        current_passengers=int(row["current_passengers"]),
        prior_seats=int(row["prior_seats"]),
        current_seats=int(row["current_seats"]),
        prior_departures=int(row["prior_departures"]),
        current_departures=int(row["current_departures"]),
    )


def cohort_rows(facts: dict) -> list[dict]:
    """Eligible metrics without scores, so a later weight change uses the full cohort."""
    keys = (
        "code",
        "growth",
        "utilization",
        "volume",
        "prior_passengers",
        "current_passengers",
        "prior_seats",
        "current_seats",
        "prior_departures",
        "current_departures",
    )
    return [{key: row[key] for key in keys} for row in facts["rows"]]


def _period_for(
    store: DataStore,
    code: str,
    prior_year: int,
    current_year: int,
    months: list[int],
) -> AirportPeriod:
    prior_complete, prior, missing_prior = _totals(store, code, prior_year, months)
    current_complete, current, missing_current = _totals(store, code, current_year, months)
    return AirportPeriod(
        code=code,
        prior_passengers=None if prior is None else prior[0],
        prior_seats=None if prior is None else prior[1],
        prior_departures=None if prior is None else prior[2],
        prior_complete=prior_complete,
        current_passengers=None if current is None else current[0],
        current_seats=None if current is None else current[1],
        current_departures=None if current is None else current[2],
        current_complete=current_complete,
        missing_prior_months=tuple(missing_prior),
        missing_current_months=tuple(missing_current),
    )


def _totals(
    store: DataStore, code: str, year: int, months: list[int]
) -> tuple[bool, tuple[int, int, int] | None, list[int]]:
    subset = store.traffic[
        (store.traffic["code"] == code)
        & (store.traffic["year"] == year)
        & (store.traffic["month"].isin(months))
    ]
    present = {int(month) for month in subset["month"]}
    missing = [month for month in months if month not in present]
    if missing or subset.empty:
        return False, None, missing or list(months)
    return (
        True,
        (
            int(subset["passengers"].sum()),
            int(subset["seats"].sum()),
            int(subset["departures"].sum()),
        ),
        [],
    )


def _cohort_codes(action: Action, store: DataStore) -> list[str]:
    if action.region == "new_england":
        codes = [
            code
            for code, row in store.by_code.items()
            if row.state in NEW_ENGLAND_STATES and code in store.commercial_codes
        ]
    elif action.region:
        codes = [
            code
            for code, row in store.by_code.items()
            if row.state == action.region and code in store.commercial_codes
        ]
    else:
        codes = list(action.airports)
        _require_commercial(store, codes)
    if not codes:
        raise AnalystError("No airports in that selection have traffic in the snapshot.")
    return sorted(codes)


def _region_directory_codes(action: Action, store: DataStore) -> list[str]:
    if action.region == "new_england":
        return [code for code, row in store.by_code.items() if row.state in NEW_ENGLAND_STATES]
    if action.region:
        return [code for code, row in store.by_code.items() if row.state == action.region]
    return []


def _traffic_years(action: Action, store: DataStore) -> tuple[int, int]:
    current = action.current_year or int(store.manifest.get("default_current_year"))
    prior = action.prior_year or int(store.manifest.get("default_prior_year"))
    if prior >= current:
        raise AnalystError("The comparison needs an earlier year and a later year.")
    for year in (prior, current):
        if not store.traffic_months(year):
            raise AnalystError(f"The snapshot has no T-100 months in {year}.")
    return prior, current


def _required_months(action: Action, store: DataStore, current: int, prior: int) -> list[int]:
    current_months = store.traffic_months(current)
    prior_months = store.traffic_months(prior)
    available = sorted(set(current_months) & set(prior_months))
    if action.months is None:
        if not available:
            raise AnalystError("The two traffic years have no months in common.")
        return available
    missing = [month for month in action.months if month not in available]
    if len(missing) == len(action.months):
        raise AnalystError("None of the requested months are in both traffic years.")
    return [month for month in action.months if month in available]


def _default_flight_year(store: DataStore) -> int:
    if store.manifest.get("default_flight_year"):
        return int(store.manifest["default_flight_year"])
    if store.ops.empty:
        raise AnalystError("The snapshot has no on-time flights.")
    return int(store.ops["year"].max())


def _common_months(
    store: DataStore, codes: list[str], year: int, requested: list[int]
) -> tuple[list[int], dict[str, list[int]]]:
    sets = []
    missing: dict[str, list[int]] = {}
    for code in codes:
        have = set(_ops_months(store, code, year))
        used = [month for month in requested if month in have]
        missing[code] = [month for month in requested if month not in have]
        sets.append(set(used))
    common = sorted(set.intersection(*sets)) if sets else []
    return common, {code: months for code, months in missing.items() if months}


def _ops_months(store: DataStore, code: str, year: int) -> list[int]:
    subset = store.ops[(store.ops["code"] == code) & (store.ops["year"] == year)]
    return sorted({int(month) for month in subset["month"]})


def _pool_ops(store: DataStore, code: str, year: int, months: list[int]) -> OpsTotals:
    subset = store.ops[
        (store.ops["code"] == code)
        & (store.ops["year"] == year)
        & (store.ops["month"].isin(months))
    ]
    if subset.empty:
        return OpsTotals()
    return OpsTotals(
        scheduled=int(subset["scheduled"].sum()),
        cancelled=int(subset["cancelled"].sum()),
        diverted=int(subset["diverted"].sum()),
        noncancelled=int(subset["noncancelled"].sum()),
        depdelay_known=int(subset["depdelay_known"].sum()),
        delayed_15=int(subset["delayed_15"].sum()),
        taxi_sum=float(subset["taxi_sum"].sum()),
        taxi_n=int(subset["taxi_n"].sum()),
    )


def _ops_dict(store: DataStore, code: str, ops: OpsTotals) -> dict:
    delay = delay_rate(ops)
    cancel = cancellation_rate(ops)
    return {
        "code": code,
        "name": store.name_of(code),
        "scheduled": ops.scheduled,
        "cancelled": ops.cancelled,
        "diverted": ops.diverted,
        "noncancelled": ops.noncancelled,
        "depdelay_known": ops.depdelay_known,
        "delayed_15": ops.delayed_15,
        "delay_rate": None if delay is None else float(delay),
        "taxi_mean": mean_taxi_out(ops),
        "taxi_n": ops.taxi_n,
        "cancel_rate": None if cancel is None else float(cancel),
        "per_1000": per_thousand(cancel),
    }


def _ops_from_dict(payload: dict) -> OpsTotals:
    return OpsTotals(
        scheduled=payload["scheduled"],
        cancelled=payload["cancelled"],
        diverted=payload["diverted"],
        noncancelled=payload["noncancelled"],
        depdelay_known=payload["depdelay_known"],
        delayed_15=payload["delayed_15"],
        taxi_sum=(payload["taxi_mean"] or 0) * payload["taxi_n"],
        taxi_n=payload["taxi_n"],
    )


def _worse_code(sides: list[dict], key: str) -> str | None:
    values = [(side["code"], side[key]) for side in sides if side[key] is not None]
    if len(values) < 2:
        return None
    if values[0][1] == values[1][1]:
        return None
    return max(values, key=lambda item: item[1])[0]


def _distance_pairs(store: DataStore, code: str, year: int, months: list[int]) -> list[tuple[float, int]]:
    subset = store.distances[
        (store.distances["code"] == code)
        & (store.distances["year"] == year)
        & (store.distances["month"].isin(months))
    ]
    if subset.empty:
        return []
    grouped = subset.groupby("distance_miles", as_index=False)["departures"].sum()
    return [
        (float(row.distance_miles), int(row.departures))
        for row in grouped.itertuples(index=False)
    ]


def _sum_ops_column(store: DataStore, code: str, year: int, months: list[int], column: str) -> int:
    subset = store.ops[
        (store.ops["code"] == code)
        & (store.ops["year"] == year)
        & (store.ops["month"].isin(months))
    ]
    if subset.empty or column not in subset:
        return 0
    return int(subset[column].sum())


def _month_rows(store: DataStore, code: str, year: int, months: list[int]) -> list[dict | None]:
    subset = store.traffic[
        (store.traffic["code"] == code) & (store.traffic["year"] == year)
    ]
    by_month = {int(row.month): row for row in subset.itertuples(index=False)}
    rows: list[dict | None] = []
    for month in months:
        row = by_month.get(month)
        if row is None:
            rows.append(None)
        else:
            rows.append(
                {
                    "month": month,
                    "passengers": int(row.passengers),
                    "seats": int(row.seats),
                    "departures": int(row.departures),
                }
            )
    return rows


def _growth_pair(current_rows: list[dict | None], prior_rows: list[dict | None], months: list[int]) -> dict | None:
    if any(row is None for row in current_rows) or any(row is None for row in prior_rows):
        return None
    current = [row for row in current_rows if row is not None]
    prior = [row for row in prior_rows if row is not None]
    prior_passengers = sum(row["passengers"] for row in prior)
    prior_seats = sum(row["seats"] for row in prior)
    prior_departures = sum(row["departures"] for row in prior)
    current_passengers = sum(row["passengers"] for row in current)
    current_seats = sum(row["seats"] for row in current)
    current_departures = sum(row["departures"] for row in current)
    if prior_passengers <= 0 or prior_seats <= 0 or prior_departures <= 0:
        return None
    return {
        "months": months,
        "passenger_growth": current_passengers / prior_passengers - 1,
        "seat_growth": current_seats / prior_seats - 1,
        "departure_growth": current_departures / prior_departures - 1,
        "current_passengers": current_passengers,
        "prior_passengers": prior_passengers,
        "current_seats": current_seats,
        "prior_seats": prior_seats,
        "current_departures": current_departures,
        "prior_departures": prior_departures,
    }


def _require_commercial(store: DataStore, codes: list[str]) -> None:
    for code in codes:
        if code in store.commercial_codes:
            continue
        if code in store.directory_codes:
            raise AnalystError(
                f"{store.name_of(code)} ({code}) is in the FAA facility list but has no "
                "T-100 or on-time rows in this snapshot. I will not substitute zeros."
            )
        raise AnalystError(
            f"I don't have {code} in this snapshot, so I will not estimate it."
        )


def _sources(facts: dict) -> list[tuple[str, str]]:
    """Link the source files for this result's actual flight window."""
    links = []
    if facts["kind"] in {"ranking", "ranking_explain", "demand"}:
        links.extend([
            ("BTS T-100 origin summary", T100_URL),
            ("NTAD aviation facilities", NTAD_URL),
        ])
    flights = facts if facts["kind"] in {"congestion", "long_haul"} else facts.get("disruption")
    if flights:
        links.append(("BTS on-time field guide", ONTIME_FIELDS_URL))
        year = flights["year"]
        for month in flights["months"]:
            links.append((
                f"BTS on-time flights, {MONTH_NAMES[month]} {year} (ZIP)",
                ONTIME_ZIP_PATTERN.format(year=year, month=month),
            ))
    return links


def month_span(year: int, months: list[int]) -> str:
    if not months:
        return str(year)
    if months == list(range(1, 13)):
        return f"calendar {year}"
    if months == list(range(months[0], months[-1] + 1)):
        if len(months) == 1:
            return f"{MONTH_NAMES[months[0]]} {year}"
        return f"{MONTH_NAMES[months[0]]}–{MONTH_NAMES[months[-1]]} {year}"
    names = ", ".join(MONTH_NAMES[month][:3] for month in months)
    return f"{names} {year}"
