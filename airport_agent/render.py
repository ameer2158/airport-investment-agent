"""Turn tool facts into plain-language answers. Wording is not allowed to invent numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from airport_agent.sources import SCORE_LEAD_GAP
from airport_agent.tools import ToolResult, month_span


@dataclass
class Answer:
    lead: str
    body: str
    caveat: str
    assumptions: list[str] = field(default_factory=list)
    table_columns: list[str] = field(default_factory=list)
    table_rows: list[dict] = field(default_factory=list)
    chart_title: str | None = None
    chart_rows: list[dict] | None = None
    follow_up: str | None = None
    calculation: str = ""
    coverage: str = ""
    sources: list[tuple[str, str]] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    result_ids: list[str] = field(default_factory=list)
    topic: str = ""
    planner_source: str = "fallback"
    model_note: str | None = None
    provider: str = "demo"
    model_id: str = ""
    elapsed_seconds: float | None = None
    used_fallback: bool = False
    validated_intent: str = ""


def render_result(
    result: ToolResult,
    planner_source: str,
    model_note: str | None,
    *,
    provider: str = "demo",
    model_id: str = "",
    elapsed_seconds: float | None = None,
    used_fallback: bool = False,
    validated_intent: str = "",
) -> Answer:
    if result.kind == "clarify":
        answer = _clarify(result.facts.get("message") or "")
    elif result.kind == "ranking":
        answer = _ranking(result)
    elif result.kind == "congestion":
        answer = _congestion(result)
    elif result.kind == "long_haul":
        answer = _long_haul(result)
    elif result.kind == "demand":
        answer = _demand(result)
    elif result.kind == "ranking_explain":
        answer = _ranking_explain(result)
    elif result.kind == "why":
        answer = _why(result)
    else:
        answer = _clarify("I can't answer that with the tools in this app.")
    answer.planner_source = planner_source
    answer.model_note = model_note
    answer.provider = provider
    answer.model_id = model_id
    answer.elapsed_seconds = elapsed_seconds
    answer.used_fallback = used_fallback
    answer.validated_intent = validated_intent
    answer.assumptions = list(result.assumptions) + [
        item for item in answer.assumptions if item not in result.assumptions
    ]
    return answer


def _clarify(message: str) -> Answer:
    return Answer(
        lead=message,
        body="",
        caveat="No figure was calculated for this question.",
        topic="clarify",
    )


def _ranking(result: ToolResult) -> Answer:
    facts = result.facts
    rows = facts["rows"]
    period = (
        f"{month_span(facts['prior_year'], facts['months'])} to "
        f"{month_span(facts['current_year'], facts['months'])}"
    )
    if facts["eligible_count"] == 0:
        lead = "No airport in this selection passes the screen."
    elif facts["insufficient_peers"]:
        lead = (
            f"Only {facts['eligible_count']} airport"
            f"{'' if facts['eligible_count'] == 1 else 's'} pass the screen, "
            "which is too few peers for a relative score."
        )
    elif facts["tie"]:
        first, second = rows[0], rows[1]
        lead = (
            f"{first['name']} ({first['code']}) and {second['name']} ({second['code']}) "
            f"are tied at {_score(first['score'])} on the screening index."
        )
    else:
        first, second = rows[0], rows[1]
        gap = facts["lead_gap"]
        if gap < SCORE_LEAD_GAP:
            lead = (
                f"{first['name']} ({first['code']}) ranks first, but the lead over "
                f"{second['code']} is only {gap:.1f} points."
            )
        else:
            lead = (
                f"{first['name']} ({first['code']}) is the strongest screening candidate, "
                f"{gap:.1f} points ahead of {second['code']}."
            )
    body_parts = [
        (
            f"{facts['eligible_count']} airports are eligible for {period.replace(' to ', ' versus ')}. "
            f"The screen requires both years to be complete, current seats above zero, "
            f"and at least {facts['min_prior_passengers']:,} prior-year departing passengers."
        )
    ]
    if facts["facilities_without_traffic"]:
        body_parts.append(
            f"{facts['facilities_without_traffic']} other facilities in the FAA layer have "
            "no T-100 origin traffic here and were not scored."
        )
    if rows and not facts["insufficient_peers"]:
        body_parts.append(_top_changes(rows[:3]))
        body_parts.append(facts["counterargument"])
        body_parts.append(facts["diligence"])
    elif rows:
        body_parts.append("Raw growth, seat use, and passenger volume are in the table.")
    body_parts.append(_tie_note(rows))
    body_parts.append(_exclusion_summary(facts["excluded"]))
    body_parts.append(
        f"The {facts['min_prior_passengers']:,}-passenger cutoff is a judgment call. "
        "It limits small-base growth rates, and a different cutoff changes every rank "
        "because the index is relative."
    )
    table_rows = [_ranking_table_row(row) for row in rows]
    chart = None
    if rows and rows[0].get("score") is not None:
        chart = [{"Airport": row["code"], "Score": row["score"]} for row in rows]
    follow = "Why did the first beat the second?" if len(rows) >= 2 and not facts["insufficient_peers"] else None
    return Answer(
        lead=lead,
        body=" ".join(part for part in body_parts if part),
        caveat=(
            "This is a relative screening index, not evidence that the terminal is full "
            "and not a forecast of profit."
        ),
        table_columns=list(table_rows[0].keys()) if table_rows else [],
        table_rows=table_rows,
        chart_title="Screening score" if chart else None,
        chart_rows=chart,
        follow_up=follow,
        calculation=_ranking_calculation(facts),
        coverage=_ranking_coverage(facts),
        sources=result.sources,
        facts=facts,
        result_ids=result.result_ids,
        topic="ranking",
    )


def _congestion(result: ToolResult) -> Answer:
    facts = result.facts
    left, right = facts["airports"]
    period = month_span(facts["year"], facts["months"])
    if facts.get("focus") == "cancellations":
        lead = _cancellation_lead(left, right)
    elif facts.get("focus") == "taxi":
        lead = _taxi_lead(left, right)
    elif facts["delay_gap_pp"] is None:
        lead = f"I can't compute a delay-rate gap for {left['code']} and {right['code']} because a denominator is zero."
    elif abs(facts["delay_gap_pp"]) <= 1e-9:
        lead = (
            f"{left['code']} and {right['code']} have the same departure-delay rate, "
            f"{_rate(left['delay_rate'])}."
        )
    else:
        higher, lower = (left, right) if facts["delay_gap_pp"] > 0 else (right, left)
        lead = (
            f"{higher['code']}'s departure-delay rate is {_rate(higher['delay_rate'])}, "
            f"{abs(facts['delay_gap_pp']):.1f} percentage points above {lower['code']} "
            f"at {_rate(lower['delay_rate'])}."
        )
    agreement = (
        "Delay, taxi-out, and cancellations point the same way."
        if facts["indicators_agree"]
        else "The indicators do not agree, so I will not call one airport more congested."
    )
    body = " ".join(
        [
            f"The comparison uses {period} and the same domestic reporting-carrier flights.",
            agreement,
            (
                f"Mean taxi-out is {_one(left['taxi_mean'])} minutes at {left['code']} "
                f"({left['taxi_n']:,} flights) and {_one(right['taxi_mean'])} minutes at "
                f"{right['code']} ({right['taxi_n']:,} flights)."
            ),
            (
                f"Cancellations per 1,000 scheduled flights are {_one(left['per_1000'])} "
                f"at {left['code']} ({left['cancelled']:,} of {left['scheduled']:,}) and "
                f"{_one(right['per_1000'])} at {right['code']} "
                f"({right['cancelled']:,} of {right['scheduled']:,}). "
                "Those are rates, not raw counts."
            ),
            _missing_month_sentence(facts.get("missing_months") or {}),
        ]
    )
    columns = [
        "Airport",
        "Delay rate",
        "Delayed flights",
        "Flights with a delay value",
        "Mean taxi-out minutes",
        "Taxi sample",
        "Cancellations per 1,000",
        "Cancelled",
        "Scheduled",
    ]
    table = []
    for side in facts["airports"]:
        table.append(
            {
                "Airport": f"{side['name']} ({side['code']})",
                "Delay rate": _rate(side["delay_rate"]),
                "Delayed flights": f"{side['delayed_15']:,}",
                "Flights with a delay value": f"{side['depdelay_known']:,}",
                "Mean taxi-out minutes": _one(side["taxi_mean"]),
                "Taxi sample": f"{side['taxi_n']:,}",
                "Cancellations per 1,000": _one(side["per_1000"]),
                "Cancelled": f"{side['cancelled']:,}",
                "Scheduled": f"{side['scheduled']:,}",
            }
        )
    follow = None if facts.get("focus") == "cancellations" else (
        "Which had more cancellations per 1,000 scheduled flights?"
    )
    return Answer(
        lead=lead,
        body=body,
        caveat=(
            "Delays, taxi-out, and cancellations can reflect weather, air traffic control, "
            "or airline operations. They do not by themselves identify a crowded terminal."
        ),
        table_columns=columns,
        table_rows=table,
        follow_up=follow,
        calculation=_congestion_calculation(facts),
        coverage=f"{period}. {facts['population']}",
        sources=result.sources,
        facts=facts,
        result_ids=result.result_ids,
        topic="congestion",
    )


def _long_haul(result: ToolResult) -> Answer:
    facts = result.facts
    period = month_span(facts["year"], facts["months"])
    threshold = facts["threshold"]
    if facts["eligible"] == 0:
        lead = (
            f"I can't compute a long-haul share for {facts['code']} because no departed "
            f"flight in {period} has a usable distance."
        )
    else:
        lead = (
            f"Among domestic reporting-carrier flights that actually departed "
            f"{facts['name']} ({facts['code']}), {_one(facts['percent'])}% were at least "
            f"{threshold:,.0f} statute miles ({facts['qualifying']:,} of {facts['eligible']:,})."
        )
    body = (
        f"The window is {period}. Each departed flight with a valid scheduled distance is "
        f"counted once, including repeated service on the same route. Diverted flights that "
        f"departed stay in the count at their scheduled distance "
        f"({facts['diverted']:,} diverted flights are inside the operated set, not a separate share). "
        f"Cancelled flights ({facts['cancelled']:,}) are excluded. "
        f"Departed flights with a missing or implausible distance are excluded "
        f"({facts['missing_distance']:,}) and are not treated as short haul."
    )
    if facts.get("max_distance") is not None:
        body += f" The longest scheduled distance in this sample is {facts['max_distance']:,.0f} miles."
    if facts["missing_months"]:
        body += " Months with no on-time rows were left out rather than filled with zeros: " + ", ".join(
            str(month) for month in facts["missing_months"]
        ) + "."
    follow = "Use 3,000 miles instead" if threshold <= 2500 else (
        None if facts["code"] == "SEA" else "What about Seattle?"
    )
    caveat = (
        "This is domestic reporting-carrier coverage. International and cargo operations "
        "can materially change the answer"
        + (", especially at Anchorage." if facts["code"] == "ANC" else ".")
    )
    return Answer(
        lead=lead,
        body=body,
        caveat=caveat,
        follow_up=follow,
        calculation=(
            f"Share = 100 × {facts['qualifying']:,} / {facts['eligible']:,} "
            f"at a threshold of {threshold:,.0f} statute miles. "
            "Distance is the scheduled nonstop distance on the on-time record."
        ),
        coverage=f"{period}. {facts['population']}",
        sources=result.sources,
        facts=facts,
        result_ids=result.result_ids,
        topic="long_haul",
    )


def _demand(result: ToolResult) -> Answer:
    facts = result.facts
    scenario = facts["scenario"]
    name = facts["name"]
    code = facts["code"]
    lead = (
        f"The number of additional flights travelers would have booked at {name} ({code}) "
        "is unknown."
    )
    parts = [_demand_evidence(facts)]
    target_pct = scenario["target"] * 100
    parts.append(
        f"The separate capacity scenario, at {target_pct:.0f}% target seat use and "
        f"{scenario['seats_per_flight']}-seat aircraft, comes to {scenario['extra_seats']:,} "
        f"extra seats and {scenario['flights']:,} hypothetical departures. "
        "Each month is rounded up on its own, then added. "
        "That is not unmet demand, route feasibility, or a return."
    )
    if "delta_flights" in scenario:
        parts.append(
            f"Compared with the {scenario['previous_target'] * 100:.0f}% target, "
            f"this is a change of {scenario['delta_flights']:+,} departures and "
            f"{scenario['delta_seats']:+,} extra seats. The aircraft size and the months "
            "are unchanged."
        )
    if scenario["flights"] == 0:
        parts.append(
            "Zero scenario flights only means observed passengers already fit under the "
            "target. Latent demand is still unknown."
        )
    pooled = facts["pooled_utilization"]
    if pooled is not None and pooled < scenario["target"] and scenario["flights"] > 0:
        parts.append(
            f"The year as a whole is already under the {scenario['target'] * 100:.0f}% target, "
            "at "
            f"{pooled * 100:.2f}% seat use. The scenario is still positive because a slack month "
            "does not offset a fuller month."
        )
    parts.append(
        "Monthly totals hide route and time-of-day constraints. Spare seats on one "
        "itinerary do not serve a different peak."
    )
    follow = None
    if abs(scenario["target"] - 0.85) < 1e-9:
        follow = "What if we target 80% instead?"
    elif abs(scenario["target"] - 0.80) < 1e-9:
        follow = "What if we target 75% instead?"
    return Answer(
        lead=lead,
        body=" ".join(parts),
        caveat=(
            "Unsuccessful booking attempts are not in these sources. Cancellations, full "
            "aircraft, and the gap between seats and passengers are not lost sales."
        ),
        table_columns=["Month", "Passengers", "Seats", "Seat use", "Extra seats", "Scenario departures"],
        table_rows=[
            {
                "Month": month_span(item["year"], [item["month"]]),
                "Passengers": f"{item['passengers']:,}",
                "Seats": f"{item['seats']:,}",
                "Seat use": "n/a" if item["utilization"] is None else f"{item['utilization'] * 100:.2f}%",
                "Extra seats": f"{item['extra_seats']:,}",
                "Scenario departures": f"{item['scenario_flights']:,}",
            }
            for item in facts["month_detail"]
        ],
        chart_title="Monthly seat use",
        chart_rows=[
            {
                "Month": month_span(item["year"], [item["month"]]),
                "Seat use %": item["utilization"] * 100,
            }
            for item in facts["month_detail"]
            if item["utilization"] is not None
        ],
        follow_up=follow,
        calculation=_demand_calculation(facts),
        coverage=_demand_coverage(facts),
        sources=result.sources,
        facts=facts,
        result_ids=result.result_ids,
        topic="demand",
    )


def _ranking_explain(result: ToolResult) -> Answer:
    facts = result.facts
    rows = facts["rows"]
    if facts["insufficient_peers"] or len(rows) < 2 or rows[0].get("score") is None:
        lead = "The eligible set still has fewer than three airports, so equal weights do not create a score."
        body = "Raw metrics are unchanged. Add airports or relax the screen before comparing weights."
        follow = None
    elif facts["mode"] == "equal_weights":
        lead, body = _equal_weight_copy(facts)
        follow = "Compare the top two"
    else:
        lead, body = _head_to_head_copy(facts)
        follow = "Would equal weights change the winner?" if facts["mode"] == "why_first" else "Why did the first beat the second?"
    return Answer(
        lead=lead,
        body=body,
        caveat=(
            "The comparison uses the full eligible cohort. It does not rescale the top of the table, "
            "and it is still not a profit estimate."
        ),
        table_columns=list(_ranking_table_row(rows[0]).keys()) if rows else [],
        table_rows=[_ranking_table_row(row) for row in rows],
        follow_up=follow,
        calculation=_ranking_calculation(facts),
        coverage=f"Eligible airports in the original cohort: {facts['eligible_count']}.",
        sources=result.sources,
        facts=facts,
        result_ids=result.result_ids,
        topic="ranking",
    )


def _why(result: ToolResult) -> Answer:
    payload = result.facts["payload"]
    topic = result.facts["topic"]
    if topic == "congestion":
        wrapped = ToolResult("congestion", payload, sources=result.sources, result_ids=result.result_ids)
        answer = _congestion(wrapped)
        answer.lead = "The comparison is descriptive, not a terminal-capacity finding. " + answer.lead
        answer.follow_up = None
        return answer
    if topic == "long_haul":
        wrapped = ToolResult("long_haul", payload, sources=result.sources, result_ids=result.result_ids)
        answer = _long_haul(wrapped)
        answer.follow_up = None
        return answer
    if topic == "demand":
        wrapped = ToolResult("demand", payload, sources=result.sources, result_ids=result.result_ids)
        answer = _demand(wrapped)
        answer.follow_up = None
        return answer
    if topic == "ranking":
        wrapped = ToolResult("ranking", payload, sources=result.sources, result_ids=result.result_ids)
        answer = _ranking(wrapped)
        answer.follow_up = "Why did the first beat the second?"
        return answer
    return _clarify("I don't have a prior result to explain.")


def _name_list(codes: list[str]) -> str:
    if not codes:
        return "none"
    if len(codes) == 1:
        return codes[0]
    if len(codes) == 2:
        return f"{codes[0]} and {codes[1]}"
    return ", ".join(codes[:-1]) + f", and {codes[-1]}"


def _equal_weight_copy(facts: dict) -> tuple[str, str]:
    winners = _name_list(facts["winners"])
    baseline = _name_list(facts["baseline_winners"])
    count = facts["eligible_count"]
    weights = facts["baseline_weights"]
    if not facts["winner_changed"]:
        lead = f"Equal weights would not change the leader. {winners} still ranks first among all {count} eligible airports."
    elif len(facts["winners"]) > 1:
        lead = (
            f"Equal weights would replace {baseline} with a tie between {winners} "
            f"on all {count} eligible airports."
        )
    else:
        lead = f"Equal weights would change the leader from {baseline} to {winners} on all {count} eligible airports."
    body = (
        "Each component gets one third of the index. Ranks were recomputed on the original "
        "eligible cohort, including airports that were not in the top three. "
        f"The stored screening weights are still {weights['growth']:.0%} growth, "
        f"{weights['utilization']:.0%} seat use, and {weights['volume']:.0%} scale."
    )
    return lead, body


def _head_to_head_copy(facts: dict) -> tuple[str, str]:
    rows = facts["rows"]
    first, second = rows[0], rows[1]
    if facts.get("mode") == "compare_top_two" and _tied(first, second):
        lead = f"{first['code']} and {second['code']} are tied on the screening index."
    else:
        gap = first["score"] - second["score"]
        driver = _largest_driver(first, second)
        lead = (
            f"{first['code']} leads {second['code']} by {gap:.1f} points on the full cohort, "
            f"and the largest contribution gap is {driver}."
        )
    body = (
        f"Growth contributes {_score(first['contrib_growth'])} points for {first['code']} and "
        f"{_score(second['contrib_growth'])} for {second['code']}. "
        f"Seat use contributes {_score(first['contrib_utilization'])} and "
        f"{_score(second['contrib_utilization'])}. "
        f"Scale contributes {_score(first['contrib_volume'])} and {_score(second['contrib_volume'])}."
    )
    return lead, body


def _largest_driver(first: dict, second: dict) -> str:
    gaps = {
        "growth": first["contrib_growth"] - second["contrib_growth"],
        "seat use": first["contrib_utilization"] - second["contrib_utilization"],
        "scale": first["contrib_volume"] - second["contrib_volume"],
    }
    name = max(gaps, key=lambda key: gaps[key])
    return f"{name} ({gaps[name]:+.1f} points)"


def _demand_evidence(facts: dict) -> str:
    bits = []
    growth = facts["growth"]
    if growth is None:
        bits.append(
            "Passenger-versus-seat growth is not available because at least one required "
            "month is missing. That month was not filled with zero."
        )
    else:
        bits.append(
            f"Departing passengers changed by {growth['passenger_growth'] * 100:.1f}% "
            f"while seats changed by {growth['seat_growth'] * 100:.1f}% and departures "
            f"changed by {growth['departure_growth'] * 100:.1f}%."
        )
        if growth["passenger_growth"] > growth["seat_growth"]:
            bits.append("Passenger growth outpaced seats, which is pressure in one direction.")
        else:
            bits.append("Seats kept up with passengers, which points the other way.")
    if facts["pooled_utilization"] is not None:
        bits.append(
            f"Pooled seat use is {facts['pooled_passengers']:,} / {facts['pooled_seats']:,} "
            f"= {facts['pooled_utilization'] * 100:.2f}%."
        )
    peak = facts["peak_utilization"]
    if peak:
        bits.append(
            f"The fullest month in the window is {month_span(peak['year'], [peak['month']])} "
            f"at {peak['utilization'] * 100:.2f}%."
        )
    busy = facts["peak_passengers"]
    bits.append(
        f"The busiest month by passengers is {month_span(busy['year'], [busy['month']])} "
        f"with {busy['passengers']:,} departing passengers."
    )
    disruption = facts["disruption"]
    if disruption and disruption["delay_rate"] is not None:
        bits.append(
            f"On the separate domestic reporting-carrier file, the delay rate is "
            f"{disruption['delay_rate']:.1f}% "
            f"({disruption['delay_numerator']:,} of {disruption['delay_denominator']:,}) and "
            f"the cancellation rate is {disruption['cancel_rate']:.1f}% "
            f"({disruption['cancelled']:,} of {disruption['scheduled']:,}). "
            "Those disruptions are not a count of refused bookings."
        )
    else:
        bits.append("No on-time disruption sample is available for this airport and window.")
    return " ".join(bits)


def _demand_calculation(facts: dict) -> str:
    scenario = facts["scenario"]
    lines = [
        "For each month, extra seats = max(0, ceil(passengers / target) − seats). "
        f"Target = {scenario['target']:.2f}. Hypothetical departures = ceil(extra seats / "
        f"{scenario['seats_per_flight']}), summed across months.",
    ]
    for item in facts["month_detail"]:
        lines.append(
            f"{month_span(item['year'], [item['month']])}: passengers {item['passengers']:,}, "
            f"seats {item['seats']:,}, extra seats {item['extra_seats']:,}, "
            f"departures {item['scenario_flights']:,}."
        )
    lines.append(
        f"Total extra seats {scenario['extra_seats']:,}. "
        f"Total hypothetical departures {scenario['flights']:,}."
    )
    return " ".join(lines)


def _demand_coverage(facts: dict) -> str:
    parts = [
        month_span(facts["current_year"], facts["months"]),
        facts["population"],
    ]
    if facts["missing_months"]:
        parts.append(
            "Missing T-100 months, not treated as zero: "
            + ", ".join(str(month) for month in facts["missing_months"])
        )
    if facts["disruption"]:
        parts.append(
            "Disruption sample: "
            + month_span(facts["disruption"]["year"], facts["disruption"]["months"])
            + ". "
            + facts["disruption"]["population"]
        )
    return " ".join(parts)


def _ranking_table_row(row: dict) -> dict:
    scored = row.get("score") is not None
    return {
        "Airport": f"{row['name']} ({row['code']})",
        "Score": _score(row["score"]) if scored else "n/a",
        "Passenger growth": f"{row['growth'] * 100:.1f}%",
        "Seat use": f"{row['utilization'] * 100:.2f}%",
        "Departing passengers": f"{row['volume']:,}",
        "Growth points": _score(row["contrib_growth"]) if scored else "n/a",
        "Seat-use points": _score(row["contrib_utilization"]) if scored else "n/a",
        "Scale points": _score(row["contrib_volume"]) if scored else "n/a",
        "Seat change": _signed_pct(row.get("seat_growth")),
        "Departure change": _signed_pct(row.get("departure_growth")),
    }


def _ranking_calculation(facts: dict) -> str:
    weights = facts["weights"]
    lines = [
        "G is current departing passengers divided by prior departing passengers, minus 1. "
        "U is current passengers divided by current seats. V is current departing passengers. "
        "R(x) = (ascending average rank of x − 1) / (n − 1), with average ranks for ties. "
        f"Score = 100 × ({weights['growth']:.2f} × R(G) + {weights['utilization']:.2f} × R(U) "
        f"+ {weights['volume']:.2f} × R(V)). "
        f"n = {facts['eligible_count']}."
    ]
    for row in facts["rows"]:
        if row.get("score") is None:
            lines.append(
                f"{row['code']}: growth {row['growth'] * 100:.1f}%, "
                f"seat use {row['utilization'] * 100:.2f}%, passengers {row['volume']:,}."
            )
            continue
        lines.append(
            f"{row['code']}: ranks G {row['rank_growth']:.2f}, U {row['rank_utilization']:.2f}, "
            f"V {row['rank_volume']:.2f}; positions {row['position_growth']:.3f}, "
            f"{row['position_utilization']:.3f}, {row['position_volume']:.3f}; "
            f"score {row['score']:.4f}."
        )
    return " ".join(lines)


def _ranking_coverage(facts: dict) -> str:
    window = (
        f"{month_span(facts['prior_year'], facts['months'])} versus "
        f"{month_span(facts['current_year'], facts['months'])}. "
    )
    detail = " ".join(f"{item['code']}: {item['reason']}" for item in facts["excluded"])
    return window + facts["population"] + " " + _exclusion_summary(facts["excluded"]) + (" " + detail if detail else "")


def _top_changes(rows: list[dict]) -> str:
    bits = []
    for row in rows:
        bits.append(
            f"{row['code']} seats {_signed_pct(row.get('seat_growth'))} and departures "
            f"{_signed_pct(row.get('departure_growth'))}"
        )
    return "Observed seat and departure changes for the top of the list: " + "; ".join(bits) + "."


def _exclusion_summary(excluded: list[dict]) -> str:
    if not excluded:
        return "No airport with traffic was excluded by the screen."
    incomplete = [item for item in excluded if item["reason"].startswith("Incomplete")]
    below = [item for item in excluded if "below the" in item["reason"]]
    other = len(excluded) - len(incomplete) - len(below)
    largest = ", ".join(
        f"{item['code']} ({_passenger_count(item):,})"
        for item in sorted(below, key=_passenger_count, reverse=True)[:5]
        if _passenger_count(item) is not None
    )
    text = (
        f"{len(excluded)} airports with traffic were excluded: "
        f"{len(incomplete)} had a missing month, which was not filled with zero, and "
        f"{len(below)} were below the passenger screen"
    )
    if largest:
        text += f". The largest prior-year totals among the airports below the screen were {largest}"
    if other:
        text += f". {other} more were excluded because a total was missing or growth was undefined"
    return text + "."


def _passenger_count(item: dict) -> int:
    match = re.search(r"were ([\d,]+), below", item["reason"])
    if not match:
        return -1
    return int(match.group(1).replace(",", ""))


def _tie_note(rows: list[dict]) -> str:
    groups = []
    index = 1
    while index < len(rows):
        if rows[index].get("score") is None:
            break
        end = index
        while end + 1 < len(rows) and _tied(rows[end], rows[end + 1]):
            end += 1
        if end > index:
            groups.append(" and ".join(row["code"] for row in rows[index : end + 1]))
        index = end + 1
    if not groups:
        return ""
    return (
        "Exact ties farther down the list, broken in the table by airport code: "
        + "; ".join(groups)
        + "."
    )


def _congestion_calculation(facts: dict) -> str:
    lines = [
        "Delay rate = flights with DepDelay of at least 15 minutes / non-cancelled flights "
        "with a known DepDelay. Taxi-out is the mean of valid taxi-out minutes. "
        "Cancellations per scheduled flight use pooled counts, not an average of monthly rates. "
        f"The delay-rate gap is {facts['delay_gap_pp']} percentage points "
        "(first airport minus second)."
    ]
    for side in facts["airports"]:
        lines.append(
            f"{side['code']}: delayed {side['delayed_15']:,} / known {side['depdelay_known']:,}; "
            f"taxi sum implied by mean {side['taxi_mean']} over {side['taxi_n']:,}; "
            f"cancelled {side['cancelled']:,} / scheduled {side['scheduled']:,}."
        )
    return " ".join(lines)


def _missing_month_sentence(missing: dict) -> str:
    if not missing:
        return "Both airports have the requested months."
    bits = []
    for code, months in missing.items():
        bits.append(f"{code} is missing {', '.join(str(month) for month in months)}")
    return "The common window drops months that are not on both sides. " + "; ".join(bits) + "."


def _cancellation_lead(left: dict, right: dict) -> str:
    left_rate = left["per_1000"]
    right_rate = right["per_1000"]
    if left_rate is None or right_rate is None:
        return f"I can't compare cancellation rates for {left['code']} and {right['code']} because a schedule count is missing."
    if left["cancelled"] == right["cancelled"]:
        counts = f"{left['code']} and {right['code']} each had {left['cancelled']:,} cancellations."
    else:
        more, fewer = sorted((left, right), key=lambda row: row["cancelled"], reverse=True)
        counts = (
            f"{more['name']} had more cancellations, "
            f"{more['cancelled']:,} versus {fewer['cancelled']:,} at {fewer['code']}."
        )
    if abs(left_rate - right_rate) <= 1e-9:
        return f"{counts} Both rates were {_one(left_rate)} per 1,000 scheduled flights."
    higher, lower = (left, right) if left_rate > right_rate else (right, left)
    return (
        f"{counts} {higher['name']} had more per 1,000 scheduled flights, "
        f"{_one(higher['per_1000'])} versus {_one(lower['per_1000'])} at {lower['code']}."
    )


def _taxi_lead(left: dict, right: dict) -> str:
    if left["taxi_mean"] is None or right["taxi_mean"] is None:
        return f"I can't compare taxi-out for {left['code']} and {right['code']} because a sample is missing."
    longer, shorter = (left, right) if left["taxi_mean"] >= right["taxi_mean"] else (right, left)
    return (
        f"Mean taxi-out is {_one(longer['taxi_mean'])} minutes at {longer['code']} "
        f"and {_one(shorter['taxi_mean'])} minutes at {shorter['code']}."
    )


def _tied(first: dict, second: dict) -> bool:
    return abs(first["score"] - second["score"]) <= 1e-9


def _score(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}"


def _rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _one(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f}"


def _signed_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.1f}%"
