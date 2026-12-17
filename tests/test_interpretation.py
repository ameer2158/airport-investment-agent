"""Regression checks for phrasing, invalid follow-ups, and model airport mismatches."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from airport_agent.agent import answer_question
from airport_agent.config import Settings
from airport_agent.session import SessionMemory
from airport_agent.snapshot import load_store

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "snapshot"
ANC = "What is the percentage of long haul flights out of Anchorage airport?"


def _settings(**overrides) -> Settings:
    values = dict(base_url="https://example.invalid/v1", model="mock-model", api_key="", snapshot_dir=SNAPSHOT)
    values.update(overrides)
    return Settings(**values)


def _ranks(values: list[float]) -> list[float]:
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


def test_hand_calculated_portland_score_does_not_call_the_scorer():
    store = load_store(SNAPSHOT)
    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        SessionMemory(),
        store,
        _settings(),
    )
    rows = []
    for code in {row["code"] for row in answer.facts["rows"]}:
        current = store.traffic[(store.traffic["code"] == code) & (store.traffic["year"] == 2025)]
        prior = store.traffic[(store.traffic["code"] == code) & (store.traffic["year"] == 2024)]
        passengers = int(current.passengers.sum())
        seats = int(current.seats.sum())
        rows.append((code, passengers / int(prior.passengers.sum()) - 1, passengers / seats, passengers))
    growth = _ranks([item[1] for item in rows])
    use = _ranks([item[2] for item in rows])
    volume = _ranks([float(item[3]) for item in rows])
    count = len(rows)
    scores = {}
    for index, (code, _, _, _) in enumerate(rows):
        scores[code] = (
            40 * (growth[index] - 1)
            + 35 * (use[index] - 1)
            + 25 * (volume[index] - 1)
        ) / (count - 1)
    reported = {row["code"]: row["score"] for row in answer.facts["rows"]}
    assert reported["PWM"] == pytest.approx(scores["PWM"])
    assert reported["BOS"] == pytest.approx(scores["BOS"])


def test_fresh_mileage_paraphrase_keeps_the_year():
    store = load_store(SNAPSHOT)
    memory = SessionMemory()
    answer_question("What percentage of Anchorage departures are long haul?", memory, store, _settings())
    followed = answer_question("Try 2000 miles instead.", memory, store, _settings())
    assert (followed.facts["code"], followed.facts["year"], followed.facts["threshold"]) == ("ANC", 2025, 2000)
    dated = answer_question("Use 2,000 miles in 2025.", memory, store, _settings())
    assert (dated.facts["code"], dated.facts["year"], dated.facts["threshold"]) == ("ANC", 2025, 2000)


def test_invalid_distance_does_not_replace_the_last_valid_threshold():
    store = load_store(SNAPSHOT)
    first = SessionMemory()
    second = SessionMemory()
    answer_question(ANC, first, store, _settings())
    answer_question(ANC, second, store, _settings())
    rejected = answer_question("Use -50 miles instead.", first, store, _settings())
    assert rejected.topic == "clarify"
    kept = answer_question("Raise the cutoff to 3,000 miles.", first, store, _settings())
    untouched = answer_question("What about Seattle?", second, store, _settings())
    assert kept.facts["threshold"] == 3000 and kept.facts["code"] == "ANC"
    assert untouched.facts["code"] == "SEA" and untouched.facts["threshold"] == 2500


@pytest.mark.parametrize("provider", ["cursor", "xai"])
def test_injected_provider_cannot_swap_in_boston(provider):
    store = load_store(SNAPSHOT)
    settings = _settings(
        provider=provider,
        api_key="mock" if provider == "xai" else "",
        cursor_api_key="mock" if provider == "cursor" else "",
        cursor_model="grok-4.7",
    )
    payload = json.dumps(
        {"intent": "long_haul_share", "airports": ["BOS"], "flight_year": 2025, "long_haul_miles": 2500}
    )

    def runner(*_args):
        return payload

    def reply(_request):
        return httpx.Response(200, json={"choices": [{"message": {"content": payload}}]})

    if provider == "cursor":
        answer = answer_question(ANC, SessionMemory(), store, settings, cursor_runner=runner)
    else:
        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            answer = answer_question(ANC, SessionMemory(), store, settings, client=client)
    assert answer.used_fallback
    assert answer.facts["code"] == "ANC"
    assert answer.facts["qualifying"] == 3446


@pytest.fixture
def ask():
    memory = SessionMemory()
    store = load_store(SNAPSHOT)

    def query(question):
        return answer_question(question, memory, store, _settings())

    return query


def test_pronoun_without_a_region_and_real_state_code(ask):
    assert ask("What can you do for me?").topic == "clarify"
    assert ask("Can you help me choose an airport?").topic == "clarify"
    assert ask("Show me airports in ME.").facts["region"] == "ME"


def test_weight_changes_use_the_full_cohort_and_preserve_the_baseline(ask):
    assert ask("Rank airports in New England").result_ids[0] == "PWM"
    growth = ask("What if we use weights of 70% growth, 15% seat use and 15% volume?")
    assert growth.facts["eligible_count"] == 10
    assert growth.result_ids[0] == "HVN"
    assert growth.facts["rows"][0]["score"] == pytest.approx(81 + 2 / 3)
    assert ask("Use weights 15/15/70 instead.").result_ids[0] == "BOS"
    assert ask("Try weights 15/15/80.").topic == "clarify"
    equal = ask("Would equal weights change the winner?")
    assert set(equal.facts["winners"]) == {"PWM", "BOS"}
    assert equal.facts["baseline_weights"]["volume"] == 0.7
    assert "70% scale" in equal.body


def test_delays_replace_the_previous_comparison_focus(ask):
    ask("Compare congestion at LAX and SNA.")
    assert "taxi-out" in ask("What about taxi-out time?").lead.lower()
    assert "19.2%" in ask("What about delays?").lead
    assert "1,315" in ask("Which one has more cancellations?").lead
    assert "18.1%" in ask("Which one has more delays?").lead


def test_tied_cancellation_counts_can_have_different_rates(ask):
    answer = ask("Compare cancellations at ACK and BTV in September 2025.")
    assert "each had 2 cancellations" in answer.lead
    assert "more per 1,000" in answer.lead


def test_invalid_seat_counts_leave_the_scenario_intact(ask):
    ask("What is the unmet demand at SFO?")
    ask("What if we target 80% instead?")
    ask("Assume 180 seats per aircraft.")
    for seats in ("-180", "−35", "0", "1.5", "601", "1000"):
        assert ask(f"Use {seats} seats instead.").topic == "clarify"
    assert ask("Keep the same assumptions but use another airport.").topic == "clarify"
    result = ask("LAX").facts
    assert result["code"] == "LAX"
    assert result["scenario"]["target"] == 0.8
    assert result["scenario"]["seats_per_flight"] == 180


def test_model_cannot_override_explicit_mileage(monkeypatch):
    monkeypatch.delenv("AIRPORT_AGENT_OFFLINE", raising=False)
    store = load_store(SNAPSHOT)
    memory = SessionMemory()
    settings = _settings(provider="cursor", cursor_api_key="mock", cursor_model="grok-4.7")

    def runner(*args):
        return json.dumps({"intent": "long_haul_share", "airports": ["ANC"], "long_haul_miles": 3000})

    answer_question(ANC, memory, store, _settings())
    result = answer_question("Try 2,000 miles instead.", memory, store, settings, cursor_runner=runner)
    assert result.used_fallback and result.model_note
    assert result.facts["threshold"] == 2000
    assert result.facts["qualifying"] == 4958
