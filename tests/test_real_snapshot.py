"""Checks that run against the packaged snapshot, not the synthetic fixture."""

from pathlib import Path

import pytest

from airport_agent.agent import answer_question
from airport_agent.analytics import long_haul_share, pooled_utilization, score_metrics
from airport_agent.config import Settings
from airport_agent.session import SessionMemory
from airport_agent.snapshot import load_store
from airport_agent.tools import _metric_from_dict

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "snapshot"
pytestmark = pytest.mark.skipif(not (SNAPSHOT / "manifest.json").exists(), reason="snapshot not built")


def _store():
    return load_store(SNAPSHOT)


def _settings() -> Settings:
    return Settings("https://example.invalid/v1", "test-model", "", SNAPSHOT)


def test_airport_without_ontime_rows_is_named():
    answer = answer_question(
        "Compare delay at Boston and New Haven.",
        SessionMemory(),
        _store(),
        _settings(),
    )
    assert answer.topic == "clarify"
    assert "HVN" in answer.lead
    assert "no on-time rows" in answer.lead
    assert "%" not in answer.lead


def test_state_name_does_not_select_another_airport():
    answer = answer_question(
        "What is the delay rate at Portland, Maine?",
        SessionMemory(),
        _store(),
        _settings(),
    )
    assert answer.topic == "clarify"
    assert "OWK" not in answer.lead
    assert "Maine is read as" not in " ".join(answer.assumptions)
    assert "two airports" in answer.lead.lower()


def test_lax_january_2025_matches_the_t100_extract():
    traffic = _store().traffic
    row = traffic[(traffic["code"] == "LAX") & (traffic["year"] == 2025) & (traffic["month"] == 1)].iloc[0]
    assert int(row.passengers) == 2_698_719
    assert int(row.seats) == 3_554_783
    assert int(row.departures) == 21_883


def test_real_ranking_matches_an_independent_rescore():
    store = _store()
    memory = SessionMemory()
    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        memory,
        store,
        _settings(),
    )
    assert answer.facts["eligible_count"] >= 3
    assert answer.facts["insufficient_peers"] is False
    rescored, insufficient = score_metrics(
        [_metric_from_dict(row) for row in memory.cohort],
        (0.40, 0.35, 0.25),
    )
    assert insufficient is False
    assert [row.code for row in rescored] == [row["code"] for row in answer.facts["rows"]]
    assert rescored[0].score == pytest.approx(answer.facts["rows"][0]["score"])
    leader = answer.facts["rows"][0]
    prior = int(
        store.traffic[
            (store.traffic["code"] == leader["code"]) & (store.traffic["year"] == 2024)
        ]["passengers"].sum()
    )
    current = int(
        store.traffic[
            (store.traffic["code"] == leader["code"]) & (store.traffic["year"] == 2025)
        ]["passengers"].sum()
    )
    assert leader["growth"] == pytest.approx(current / prior - 1)
    assert leader["volume"] == current
    assert leader["code"] == "PWM"
    equal = answer_question("Would equal weights change the winner?", memory, store, _settings())
    assert equal.facts["winner_changed"] is True
    assert set(equal.facts["winners"]) == {"BOS", "PWM"}


def test_anc_long_haul_matches_distance_counts():
    store = _store()
    answer = answer_question(
        "What is the percentage of long haul flights out of Anchorage airport?",
        SessionMemory(),
        store,
        _settings(),
    )
    distances = store.distances[store.distances["code"] == "ANC"]
    pairs = [
        (float(row.distance_miles), int(row.departures))
        for row in distances.groupby("distance_miles", as_index=False)["departures"].sum().itertuples(index=False)
    ]
    qualifying, eligible = long_haul_share(pairs, 2500)
    assert answer.facts["qualifying"] == qualifying
    assert answer.facts["eligible"] == eligible
    assert eligible > 0
    audit = store.manifest["audit"]
    january = store.distances[
        (store.distances["code"] == "ANC")
        & (store.distances["year"] == 2025)
        & (store.distances["month"] == 1)
    ]
    january_pairs = [(float(row.distance_miles), int(row.departures)) for row in january.itertuples(index=False)]
    assert long_haul_share(january_pairs, 2500) == (audit["at_least_2500"], audit["eligible_departures"])


def test_sfo_utilization_is_pooled_from_monthly_totals():
    store = _store()
    answer = answer_question(
        "What is the unmet flight demand in SFO airport and why?",
        SessionMemory(),
        store,
        _settings(),
    )
    months = [
        (int(row.passengers), int(row.seats))
        for row in store.traffic[(store.traffic["code"] == "SFO") & (store.traffic["year"] == 2025)].itertuples(index=False)
        if int(row.seats) > 0
    ]
    assert answer.facts["pooled_utilization"] == pytest.approx(float(pooled_utilization(months)))
    assert "unknown" in answer.lead.lower()


def test_real_conversations_do_not_invent_roi():
    store = _store()
    memory = SessionMemory()
    congestion = answer_question(
        "Compare LA and Santa Ana airport congestion levels.",
        memory,
        store,
        _settings(),
    )
    assert congestion.facts["delay_gap_pp"] is not None
    assert set(congestion.result_ids) == {"LAX", "SNA"}
    follow = answer_question(
        "Which had more cancellations per 1,000 scheduled flights?",
        memory,
        store,
        _settings(),
    )
    assert set(follow.result_ids) == {"LAX", "SNA"}
    roi = answer_question("Estimate the ROI if we expand the winner.", memory, store, _settings())
    assert roi.topic == "clarify"
    rejected = answer_question("What if we target 120% utilization at SFO?", memory, store, _settings())
    assert rejected.topic == "clarify"


def test_explanation_keeps_the_original_monthly_sources():
    store, memory, settings = _store(), SessionMemory(), _settings()
    files = store.manifest["sources"]["flights"]["files"]
    jan_mar = {item["url"] for item in files if item["month"] in (1, 2, 3)}
    for question in (
        "Compare LAX and SNA delays in Q1 2025",
        "What percentage of flights out of ANC were long haul in Q1 2025?",
        "What is the unmet flight demand at SFO in Q1 2025?",
    ):
        first = answer_question(question, memory, store, settings)
        assert {url for _, url in first.sources if url.endswith(".zip")} == jan_mar
        why = answer_question("Why?", memory, store, settings)
        assert why.sources == first.sources, question


def test_changing_mileage_keeps_the_origin_then_changing_origin_keeps_mileage():
    store, memory, settings = _store(), SessionMemory(), _settings()
    for question, code, miles, qualifying, eligible in (
        ("Of the flights that left Anchorage, what share covered at least 2,500 miles?", "ANC", 2500, 3446, 18650),
        ("Raise the cutoff to 3,000 miles.", "ANC", 3000, 914, 18650),
        ("What about Seattle?", "SEA", 3000, 0, 163487),
    ):
        answer = answer_question(question, memory, store, settings)
        assert answer.topic == "long_haul"
        facts = answer.facts
        assert (facts["code"], facts["threshold"]) == (code, miles)
        assert (facts["qualifying"], facts["eligible"]) == (qualifying, eligible)


def test_live_check_demands_cursor_and_the_right_result():
    from dataclasses import replace
    from scripts.live_cursor_check import QUESTIONS, check_turn

    store, memory, settings = _store(), SessionMemory(), _settings()
    for turn, question in enumerate(QUESTIONS, 1):
        demo = answer_question(question, memory, store, settings)
        assert not check_turn(turn, demo)
        # Synthetic metadata exercises the checker without making a live request.
        sample = replace(demo, planner_source="llm", provider="cursor", model_id="grok-4.7")
        assert check_turn(turn, sample)
        assert not check_turn(turn, replace(sample, provider="xai"))
        assert not check_turn(turn, replace(sample, used_fallback=True))
        assert not check_turn(turn, replace(sample, validated_intent="clarify"))
        assert not check_turn(turn, replace(sample, facts={}))
        assert not check_turn(turn, sample, requested_model="grok-4.6")
