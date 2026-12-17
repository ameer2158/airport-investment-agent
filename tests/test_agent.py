from pathlib import Path

import httpx
import pytest

from airport_agent.agent import answer_question
from airport_agent.config import Settings
from airport_agent.session import SessionMemory
from tests.support import build_store


def _settings(**overrides) -> Settings:
    values = dict(
        base_url="https://example.invalid/v1",
        model="test-model",
        api_key="",
        snapshot_dir=Path("."),
    )
    values.update(overrides)
    return Settings(**values)


def test_new_england_rank_followups_and_equal_weights():
    store = build_store()
    memory = SessionMemory()
    first = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        memory,
        store,
        _settings(),
    )
    assert first.facts["rows"][0]["code"] == "PWM"
    assert first.facts["rows"][0]["score"] == 87.5
    assert first.facts["eligible_count"] == 3
    assert {item["code"] for item in first.facts["excluded"]} >= {"ORH", "RUT"}
    assert first.facts["facilities_without_traffic"] >= 1
    assert "profit" in first.caveat.lower()
    assert memory.leaderboard[0] == "PWM"

    why = answer_question("Why did the first beat the second?", memory, store, _settings())
    assert "PWM" in why.lead and "BOS" in why.lead
    assert why.facts["eligible_count"] == 3

    equal = answer_question("Would equal weights change the winner?", memory, store, _settings())
    assert equal.facts["winner_changed"] is False
    assert equal.facts["eligible_count"] == 3
    assert "PWM" in equal.lead

    top = answer_question("Compare the top two", memory, store, _settings())
    assert top.facts["rows"][0]["code"] == "PWM"
    assert top.facts["rows"][1]["code"] == "BOS"


def test_congestion_followup_distinguishes_rates_from_counts():
    store = build_store()
    memory = SessionMemory()
    compared = answer_question(
        "Compare LA and Santa Ana airport congestion levels.",
        memory,
        store,
        _settings(),
    )
    assert compared.result_ids == ["LAX", "SNA"]
    assert compared.facts["delay_gap_pp"] == 8
    assert compared.facts["indicators_agree"] is False
    assert any("LAX" in item or "LA " in item for item in compared.assumptions)

    cancellations = answer_question(
        "Which had more cancellations per 1,000 scheduled flights?",
        memory,
        store,
        _settings(),
    )
    assert cancellations.result_ids == ["LAX", "SNA"]
    assert "more cancellations" in cancellations.lead.lower()
    assert "LAX" in cancellations.lead or "Los Angeles" in cancellations.lead
    assert cancellations.facts["airports"][0]["per_1000"] == 20
    assert cancellations.facts["airports"][1]["per_1000"] == 10


def test_long_haul_followups_keep_the_threshold():
    store = build_store()
    memory = SessionMemory()
    anchorage = answer_question(
        "What is the percentage of long haul flights out of Anchorage airport?",
        memory,
        store,
        _settings(),
    )
    assert anchorage.facts["qualifying"] == 8
    assert anchorage.facts["eligible"] == 10
    assert anchorage.facts["percent"] == 80
    assert "domestic" in anchorage.lead.lower()

    farther = answer_question("Use 3,000 miles instead", memory, store, _settings())
    assert farther.facts["code"] == "ANC"
    assert farther.facts["threshold"] == 3000
    assert farther.facts["qualifying"] == 5
    assert farther.facts["eligible"] == 10

    seattle = answer_question("What about Seattle?", memory, store, _settings())
    assert seattle.facts["code"] == "SEA"
    assert seattle.facts["threshold"] == 3000
    assert seattle.facts["qualifying"] == 4
    assert seattle.facts["eligible"] == 10
    assert seattle.facts["max_distance"] == 4000


def test_demand_states_the_unknown_and_recomputes_the_scenario():
    store = build_store()
    memory = SessionMemory()
    demand = answer_question(
        "What is the unmet flight demand in SFO airport and why?",
        memory,
        store,
        _settings(),
    )
    assert demand.lead.startswith("The number of additional flights")
    assert demand.facts["scenario"]["flights"] == 24
    assert demand.facts["scenario"]["extra_seats"] == 253 * 12
    assert "not unmet demand" in demand.body.lower()

    lower = answer_question("What if we target 80% instead?", memory, store, _settings())
    assert lower.facts["scenario"]["target"] == pytest.approx(0.80)
    assert lower.facts["scenario"]["flights"] == 36
    assert lower.facts["scenario"]["delta_flights"] == 12
    assert lower.facts["code"] == "SFO"


def test_paraphrases_and_topic_switch():
    store = build_store()
    memory = SessionMemory()
    ranked = answer_question(
        "Which New England airports look most worth a terminal study?",
        memory,
        store,
        _settings(),
    )
    assert ranked.facts["rows"][0]["code"] == "PWM"
    delays = answer_question(
        "How do delays at Los Angeles and John Wayne compare?",
        memory,
        store,
        _settings(),
    )
    assert delays.result_ids == ["LAX", "SNA"]
    assert delays.facts["delay_gap_pp"] == 8
    why = answer_question("Why?", memory, store, _settings())
    assert "terminal" in why.caveat.lower() or "terminal" in why.lead.lower()


def test_lower_cutoff_rescores_the_whole_cohort():
    store = build_store()
    memory = SessionMemory()
    original = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        memory,
        store,
        _settings(),
    )
    widened = answer_question(
        "What if the cutoff is at least 50,000 prior-year passengers?",
        memory,
        store,
        _settings(),
    )
    assert widened.facts["eligible_count"] == 4
    assert "ORH" in {row["code"] for row in widened.facts["rows"]}
    original_pwm = next(row["score"] for row in original.facts["rows"] if row["code"] == "PWM")
    widened_pwm = next(row["score"] for row in widened.facts["rows"] if row["code"] == "PWM")
    assert widened_pwm != original_pwm


def test_roi_unknown_airport_and_invalid_utilization_do_not_invent_numbers():
    store = build_store()
    memory = SessionMemory()
    answer_question(
        "What is the unmet flight demand in SFO airport and why?",
        memory,
        store,
        _settings(),
    )
    saved = memory.action.target_utilization
    roi = answer_question("What is the ROI of expanding BOS?", memory, store, _settings())
    assert roi.topic == "clarify"
    assert "$" not in roi.lead
    assert "14%" not in roi.lead
    assert memory.action.target_utilization == saved

    unknown = answer_question("What about ZZZ?", memory, store, _settings())
    assert unknown.topic == "clarify"
    assert "ZZZ" in unknown.lead
    assert memory.topic == "demand"

    rejected = answer_question("What if we target 120% instead?", memory, store, _settings())
    assert rejected.topic == "clarify"
    assert "120" in rejected.lead
    assert memory.action.target_utilization == saved


def test_standalone_invalid_utilization_names_the_airport():
    store = build_store()
    rejected = answer_question(
        "What if we target 120% utilization at SFO?",
        SessionMemory(),
        store,
        _settings(),
    )
    assert rejected.topic == "clarify"
    assert "120" in rejected.lead
    assert "SFO" not in rejected.lead or "was not applied" in rejected.lead or "cannot be used" in rejected.lead


def test_sessions_are_isolated():
    store = build_store()
    first = SessionMemory()
    second = SessionMemory()
    answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        first,
        store,
        _settings(),
    )
    assert second.topic is None
    assert second.leaderboard == []
    assert first.leaderboard


def test_model_timeout_uses_the_same_analytics(monkeypatch):
    store = build_store()
    memory = SessionMemory()

    class TimingOut:
        def post(self, *args, **kwargs):
            raise httpx.TimeoutException("timed out")

        def close(self):
            return None

    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        memory,
        store,
        _settings(api_key="test-key"),
        client=TimingOut(),
    )
    assert answer.planner_source == "fallback"
    assert "timed out" in (answer.model_note or "").lower()
    assert answer.facts["rows"][0]["score"] == 87.5


def test_malformed_model_output_cannot_supply_a_score():
    store = build_store()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "The score is 99."}}]}

    class Client:
        def post(self, *args, **kwargs):
            return Response()

        def close(self):
            return None

    answer = answer_question(
        "Which airports in New England are strong candidates for terminal expansion?",
        SessionMemory(),
        store,
        _settings(api_key="test-key"),
        client=Client(),
    )
    assert answer.planner_source == "fallback"
    assert answer.facts["rows"][0]["score"] == 87.5
    assert "99" not in answer.lead


def test_valid_model_plan_is_executed_by_python():
    store = build_store()

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"intent":"rank_airports","region":"new_england"}'
                        }
                    }
                ]
            }

    class Client:
        def post(self, *args, **kwargs):
            return Response()

        def close(self):
            return None

    answer = answer_question(
        "Rank New England",
        SessionMemory(),
        store,
        _settings(api_key="test-key"),
        client=Client(),
    )
    assert answer.planner_source == "llm"
    assert answer.facts["rows"][0]["code"] == "PWM"
    assert answer.facts["rows"][0]["score"] == 87.5
